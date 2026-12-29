#ifndef FOREVERVALIDATOR_CUDA_SCENE_LAYOUT_H
#define FOREVERVALIDATOR_CUDA_SCENE_LAYOUT_H

#include <cstddef>
#include <cstdint>
#include <array>
#include <vector>

#include "engine/physics/geometry/gm_surface.h"
#include "engine/scene/static_scene_model.h"

struct RaceScriptPlan;

namespace forevervalidator::simulation {

enum class CudaSceneBuildResult : std::uint8_t {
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

struct CudaSceneBuildLimits {
    std::uint32_t maximumActors = 1048576u;
    std::uint32_t maximumSurfaces = 2097152u;
    std::uint32_t maximumMaterials = 1048576u;
    std::uint32_t maximumVertices = 4194304u;
    std::uint32_t maximumTriangles = 4194304u;
    std::uint32_t maximumOctreeCells = 8388608u;
    std::uint32_t maximumAccelerationCells = 4194304u;
    std::uint32_t maximumCheckpoints = 1024u;
};

struct CudaSceneActor {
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

struct CudaSceneSurface {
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

struct CudaSceneTriangle {
    GmVec3 normal{};
    float planeDistance = 0.0f;
    std::uint32_t vertexIndices[3]{};
    GmLocalMaterialIndex material{};
};

struct CudaSceneOctreeCell {
    GmBoxAligned bounds{};
    std::uint32_t subtreeEntryCount = 1u;
    std::uint32_t containsTriangle = 0u;
    std::uint32_t triangleIndex = 0u;
};

// What the collision with a cell's triangle takes, in one read: made from the
// other tables when a scene is packed, for each cell (nothing in those without a
// triangle).
struct alignas(16) CudaSceneMeshLeaf {
    GmVec3 vertices[3]{};
    std::uint32_t material = 0u;  // of the surface's
    GmBoxAligned bounds{};
};
static_assert(sizeof(CudaSceneMeshLeaf) == 64u);

// A cell in aligned reads, for the way down the mesh to the cells near the car.
struct alignas(16) CudaSceneMeshCell {
    GmBoxAligned bounds{};
    std::uint32_t subtreeEntryCount = 1u;
    std::uint32_t hasTriangle = 0u;  // one that the surface has
};
static_assert(sizeof(CudaSceneMeshCell) == 32u);

// The rest of it for a sphere.
struct alignas(16) CudaSceneMeshLeafNormal {
    GmVec3 normal{};
    std::uint32_t unused = 0u;
};

// What the collision takes of a surface, in aligned reads; the place in the mesh's
// space first. By surface, made when a scene is packed.
struct alignas(16) CudaSceneSurfacePlace {
    GmIso4 worldToLocal{};
    GmIso4 localToWorld{};
    GmBoxAligned worldBounds{};
    std::uint32_t actorIndex = 0u;
    // Contacts with surfaces of lower ranks come first (CudaContactRank).
    std::uint32_t contactRank = 0u;
};
static_assert(sizeof(CudaSceneSurfacePlace) == 128u);

// By collision group (1, 3, then 4); in a group bodies that are not static one
// after the other, then all static ones at once.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline std::uint32_t CudaContactRank(
        std::uint32_t group, bool isStatic, std::uint32_t actorIndex) {
    constexpr std::uint32_t StaticBodies = 1u << 28u;
    return ((group == 1u ? 0u : group == 3u ? 1u : 2u) << 29u) +
            (isStatic ? StaticBodies : actorIndex);
}

struct CudaSceneAccelerationCell {
    GmBoxAligned bounds{};
    std::uint32_t subtreeEntryCount = 1u;
    std::uint32_t surfaceIndex = UINT32_MAX;
};

struct CudaSceneAccelerationRange {
    std::uint32_t firstCell = 0u;
    std::uint32_t cellCount = 0u;
};

// A block that moves, or one of its parts (TMUnlimiterMover).
struct CudaSceneMover {
    GmIso4 blockLocation{};
    float forwardLength = 1.0f;  // StaticSceneModel::BoostAxis
    std::uint32_t wave = 0u;
    std::uint32_t firstKey = 0u;
    std::uint32_t keyCount = 0u;
};

// How a surface hangs on the mover that carries it: its place is each of the
// links in turn, applied to the place of the mover.
struct CudaSceneSurfaceMotion {
    static constexpr std::uint32_t Still = 0xffffffffu;

    std::uint32_t mover = Still;
    std::uint32_t firstLink = 0u;
    std::uint32_t linkCount = 0u;
};

// Which block of the map a body belongs to, for a map with scripts.
struct CudaSceneActorBlock {
    static constexpr std::uint32_t None = 0xffffffffu;
    // Something else that is not the ground or the decoration.
    static constexpr std::uint32_t Unlisted = 0xfffffffeu;

    std::uint32_t placement = None;
    // The body that scripts change (ReplayStaticCorpus::IsMainBody).
    std::uint32_t isMainBody = 0u;
};

struct CudaHostScene {
    static constexpr std::uint32_t SchemaVersion = 2u;

    std::uint32_t schemaVersion = SchemaVersion;
    std::uint64_t deterministicHash = 0u;
    std::vector<CudaSceneActor> actors;
    std::vector<CudaSceneSurface> surfaces;
    std::vector<std::uint32_t> materials;
    std::vector<GmVec3> vertices;
    std::vector<CudaSceneTriangle> triangles;
    std::vector<CudaSceneOctreeCell> octreeCells;
    // Per collision group: a branch for each corpus that is not static (the
    // CPU tests those as pairs, first), then the root of the static tree.
    std::array<CudaSceneAccelerationRange, 5u> accelerationGroups{};
    std::vector<CudaSceneAccelerationCell> accelerationCells;
    // Blocks that move. The surfaces of such a block hold the place it was put
    // at; their `worldBounds` hold every place it goes through. All four are
    // empty for a map without them, otherwise `surfaceMotions` has an entry
    // for each surface.
    std::vector<CudaSceneMover> movers;
    std::vector<tmunlimiter_motion::Key> motionKeys;
    std::vector<CudaSceneSurfaceMotion> surfaceMotions;
    std::vector<GmIso4> motionLinks;
    // Only for a map with scripts: for each actor and surface; the name of
    // the surface's part is at its place in `names`, up to a 0.
    std::vector<CudaSceneActorBlock> actorBlocks;
    std::vector<std::uint32_t> surfaceNames;
    std::vector<std::uint8_t> names;

    void Clear() noexcept;
    bool Valid(const CudaSceneBuildLimits &limits = {}) const noexcept;
};

CudaSceneBuildResult BuildCudaHostScene(
        const StaticSceneModelCollection &source,
        CudaHostScene *destination,
        const CudaSceneBuildLimits &limits = {},
        // Of the map: what they may change has to be there.
        const RaceScriptPlan *scripts = nullptr) noexcept;
const char *CudaSceneBuildResultName(
        CudaSceneBuildResult result) noexcept;

}  // namespace forevervalidator::simulation

#endif
