#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "engine/physics/geometry/gm_surface.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_boxes.h"

struct OptimizedCpuStaticMeshTriangleSidecarTestAccess;

struct OptimizedCpuStaticMeshTriangleData {
    std::array<GmVec3, 3> vertices{};
    std::array<GmVec3, 3> edgeDirections{};
    std::array<GmVec3, 3> edgeNormals{};
    GmVec3 normal{};
    GmLocalMaterialIndex material;
};

// A triangle's plane in the mesh's space, to tell cheaply that something is
// out of its reach.
struct OptimizedCpuStaticMeshTrianglePlane {
    // Of unit length; zero for a triangle without an area.
    GmVec3 normal{};
    // How much farther off than its points the plane and the edges can be
    // within reach of the triangle: narrow triangles tilt with the rounding of
    // their points.
    float slack = 0.0f;
};

// Only needles have more slack than this.
inline constexpr float OptimizedCpuOrdinarySlack = 256.0f;

// How far a rotation's columns may be from unit length and right angles.
inline constexpr float OptimizedCpuRotationTolerance = 2.0e-4f;

// How far they are at most; infinite for a mirroring, which turns triangles'
// fronts around.
float OptimizedCpuRotationSkew(const GmMat3 &rotation) noexcept;

// How far off the exact collision's points can be from those of a mesh at this
// place, for queries up to this far from the origin; 0 if the place is no
// rigid motion. A triangle's plane needs its slack times as much.
float OptimizedCpuMeshPointMargin(const GmIso4 &meshIso, float extent) noexcept;

// Compiled only after the source hierarchy has passed topology validation.
// Keep every field consumed by the packet traversal in one 36-byte stream;
// the source cell's optional payload and the separate depth stream are not
// needed in the hot loop.
struct OptimizedCpuStaticMeshPacketCell {
    GmBoxAligned bounds{};
    u32 subtreeEntryCount = 0u;
    u32 triangleIndex = 0u;
    std::uint8_t depth = 0u;
    std::uint8_t containsTriangle = 0u;
    std::uint16_t unused = 0u;

    bool ContainsTriangle(void) const noexcept {
        return containsTriangle != 0u;
    }
};

// Up to eight cells with the same parent, in order, to compare their boxes
// with one query at once. A parent with more children goes on in the group of a
// last lane whose box everything meets.
struct alignas(32) OptimizedCpuStaticMeshSiblingGroup {
    static constexpr std::size_t Width = 8u;
    static constexpr u32 Inner = 0xffffffffu;

    // By axis.
    std::array<std::array<float, Width>, 3u> centers;
    std::array<std::array<float, Width>, 3u> halfExtents;
    // Inner for a cell without a triangle of its own.
    std::array<u32, Width> triangleIndices;
    // The cell of a triangle, or the group of an inner cell's first children.
    std::array<u32, Width> indices;
    // One bit for each lane in use.
    std::uint32_t lanes;
};

// What collecting a triangle takes, in the order of the cells.
struct alignas(64) OptimizedCpuStaticMeshNearTriangle {
    std::array<GmVec3, 3> vertices;
    OptimizedCpuStaticMeshTrianglePlane plane;
    u32 cellIndex;
};
static_assert(sizeof(OptimizedCpuStaticMeshNearTriangle) == 64u);
static_assert(offsetof(OptimizedCpuStaticMeshNearTriangle, plane) ==
              9u * sizeof(float));
static_assert(offsetof(OptimizedCpuStaticMeshTrianglePlane, slack) ==
              3u * sizeof(float));

// What the collision with a triangle takes, by its cell.
struct alignas(64) OptimizedCpuStaticMeshPacketTriangle {
    std::array<GmVec3, 3> vertices{};
    // Shifted to where a contact has it.
    u32 material = 0u;
    // The cell's.
    GmBoxAligned bounds{};
};
static_assert(sizeof(OptimizedCpuStaticMeshPacketTriangle) == 64u);

// What the collision of a sphere with a triangle takes, by its cell: in rows of
// four for vector registers.
struct alignas(64) OptimizedCpuStaticMeshSphereTriangle {
    // From here on three rows by axis: the start of each edge, and that of the
    // first one again.
    static constexpr std::size_t Starts = 0u;
    // The normal of each edge, and the triangle's.
    static constexpr std::size_t Normals = 3u;
    // The cell's box, y and z in the last two places. The center's second place
    // holds the bits of the material, shifted to where a contact has it, and
    // no test that a box is too far off holds in the half extents' one.
    static constexpr std::size_t BoxCenter = 6u;
    static constexpr std::size_t BoxHalf = 7u;

    float rows[8u][4u]{};
};
static_assert(sizeof(OptimizedCpuStaticMeshSphereTriangle) == 128u);

struct OptimizedCpuStaticMeshTriangleHierarchyView {
    const GmMeshOctreeCell *cells = nullptr;
    // Each cell's parent (the root's is itself).
    const u32 *parents = nullptr;
    const OptimizedCpuStaticMeshPacketCell *packetCells = nullptr;
    // As many as cells; those of cells without a triangle are empty.
    const OptimizedCpuStaticMeshPacketTriangle *packetTriangles = nullptr;
    const OptimizedCpuStaticMeshSphereTriangle *sphereTriangles = nullptr;
    std::size_t count = 0u;
    std::size_t maximumTraversalDepth = 0u;
    // A box that meets a cell's by more than this meets those of all its
    // parents, too.
    float parentMargin = 0.0f;
    // A box that holds a point of a triangle, farther inside than this, meets
    // the boxes of the triangle's cell and of all its parents.
    float pointMargin = 0.0f;
    // The largest slack of a triangle.
    float slack = 0.0f;
};

bool MeasureOptimizedCpuStaticMeshTraversalDepth(
        const GmMeshOctreeCell *cells,
        std::size_t count,
        std::size_t *maximumDepth) noexcept;

static_assert(sizeof(OptimizedCpuStaticMeshPacketCell) == 36u);
static_assert(alignof(OptimizedCpuStaticMeshPacketCell) ==
              alignof(GmBoxAligned));

// Not changed once it is built: sessions in several threads share it
// (OptimizedCpuMeshSidecars).
class OptimizedCpuStaticMeshTriangleSidecar {
public:
    bool TryBuild(const GmSurfMesh &mesh) noexcept;
    void Clear(void) noexcept;
    bool IsFor(const GmSurfMesh &mesh) const noexcept;

    const OptimizedCpuStaticMeshTriangleData &TriangleAt(
            u32 triangleIndex) const noexcept {
        return triangles_[triangleIndex];
    }

    const OptimizedCpuStaticMeshTrianglePlane &PlaneAt(
            u32 triangleIndex) const noexcept {
        return planes_[triangleIndex];
    }

    // For VisitOptimizedCpuTrianglesMeeting: the first one is that of the
    // root's children; none for a mesh without cells.
    const OptimizedCpuStaticMeshSiblingGroup *SiblingGroups(void) const
            noexcept {
        return siblingGroups_.data();
    }

    // The boxes of the cells with a triangle, to collect those near a car. The
    // other cells are not asked: the collision itself asks all of them that are
    // around a triangle.
    const OptimizedCpuNearBoxTree &NearTree(void) const noexcept {
        return nearTree_;
    }

    // In the same order.
    const OptimizedCpuStaticMeshNearTriangle *NearTriangles(void) const
            noexcept {
        return nearTriangles_.data();
    }
    std::size_t NearTriangleCount(void) const noexcept {
        return nearTriangles_.size();
    }

    bool TriangleHierarchyView(
            OptimizedCpuStaticMeshTriangleHierarchyView *result) const
            noexcept {
        if (result == nullptr || sourceCells_ == nullptr ||
            sourceCellCount_ == 0u ||
            parentCells_.size() != sourceCellCount_ ||
            packetCells_.size() != sourceCellCount_) {
            return false;
        }
        result->cells = sourceCells_;
        result->parents = parentCells_.data();
        result->packetCells = packetCells_.data();
        result->packetTriangles = packetTriangles_.data();
        result->sphereTriangles = sphereTriangles_.data();
        result->count = sourceCellCount_;
        result->maximumTraversalDepth = maximumTraversalDepth_;
        result->parentMargin = parentMargin_;
        result->pointMargin = pointMargin_;
        result->slack = slack_;
        return true;
    }

    std::size_t MaximumTraversalDepth(void) const noexcept {
        return maximumTraversalDepth_;
    }

private:
    friend struct OptimizedCpuStaticMeshTriangleSidecarTestAccess;

    const GmSurfMesh *sourceMesh_ = nullptr;
    const GmVec3 *sourceVertices_ = nullptr;
    const GmSurfMeshTriangle *sourceTriangles_ = nullptr;
    const GmMeshOctreeCell *sourceCells_ = nullptr;
    std::size_t sourceVertexCount_ = 0u;
    std::size_t sourceTriangleCount_ = 0u;
    std::size_t sourceCellCount_ = 0u;
    std::size_t maximumTraversalDepth_ = 0u;
    float parentMargin_ = 0.0f;
    float pointMargin_ = 0.0f;
    float slack_ = 0.0f;
    std::vector<u32> parentCells_;
    std::vector<OptimizedCpuStaticMeshPacketCell> packetCells_;
    std::vector<OptimizedCpuStaticMeshPacketTriangle> packetTriangles_;
    std::vector<OptimizedCpuStaticMeshSphereTriangle> sphereTriangles_;
    std::vector<OptimizedCpuStaticMeshSiblingGroup> siblingGroups_;
    OptimizedCpuNearBoxTree nearTree_;
    std::vector<OptimizedCpuStaticMeshNearTriangle> nearTriangles_;
    std::vector<OptimizedCpuStaticMeshTriangleData> triangles_;
    std::vector<OptimizedCpuStaticMeshTrianglePlane> planes_;
};
