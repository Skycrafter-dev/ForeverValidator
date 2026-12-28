#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "engine/physics/geometry/gm_surface.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_uniform_grid.h"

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

struct OptimizedCpuStaticMeshDirectTrianglePosting {
    GmBoxAligned bounds{};
    u32 triangleIndex = 0u;
};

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
    // One-based index into the optional depth-two sibling-group stream.
    // Zero preserves the ordinary per-cell traversal.
    std::uint16_t packetGroupOrdinal = 0u;

    bool ContainsTriangle(void) const noexcept {
        return containsTriangle != 0u;
    }
};

// A conservative certificate for up to four consecutive depth-two sibling
// roots. It stores the minimum and maximum child centers and the maximum child
// half extent independently per axis. The packet traversal can prove that all
// active query boxes reject every member without changing child ordering.
struct OptimizedCpuStaticMeshPacketGroup {
    GmVec4 minimumCenter{};
    GmVec4 maximumCenter{};
    GmVec3 maximumHalfExtents{};
    u32 subtreeEntryCount = 0u;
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
    // The lanes where a triangle in the cell has more than the ordinary slack.
    std::uint32_t needleLanes;
};

struct OptimizedCpuStaticMeshTriangleHierarchyView {
    const GmMeshOctreeCell *cells = nullptr;
    const std::uint8_t *depths = nullptr;
    // Each cell's parent (the root's is itself).
    const u32 *parents = nullptr;
    const OptimizedCpuStaticMeshPacketCell *packetCells = nullptr;
    const OptimizedCpuStaticMeshPacketGroup *packetGroups = nullptr;
    // The first one is that of the root's children.
    const OptimizedCpuStaticMeshSiblingGroup *siblingGroups = nullptr;
    std::size_t count = 0u;
    std::size_t packetGroupCount = 0u;
    std::size_t maximumTraversalDepth = 0u;
    // A box that meets a cell's by more than this meets those of all its
    // parents, too.
    float parentMargin = 0.0f;
    // The largest slack of a triangle.
    float slack = 0.0f;
};

bool MeasureOptimizedCpuStaticMeshTraversalDepth(
        const GmMeshOctreeCell *cells,
        std::size_t count,
        std::size_t *maximumDepth) noexcept;

static_assert(std::is_standard_layout_v<
              OptimizedCpuStaticMeshDirectTrianglePosting>);
static_assert(offsetof(OptimizedCpuStaticMeshDirectTrianglePosting,
                       triangleIndex) == sizeof(GmBoxAligned));
static_assert(sizeof(OptimizedCpuStaticMeshDirectTrianglePosting) ==
              sizeof(GmBoxAligned) + sizeof(u32));
static_assert(alignof(OptimizedCpuStaticMeshDirectTrianglePosting) ==
              alignof(GmBoxAligned));
static_assert(sizeof(OptimizedCpuStaticMeshPacketCell) == 36u);
static_assert(alignof(OptimizedCpuStaticMeshPacketCell) ==
              alignof(GmBoxAligned));
static_assert(sizeof(OptimizedCpuStaticMeshPacketGroup) == 48u);
static_assert(alignof(OptimizedCpuStaticMeshPacketGroup) ==
              alignof(GmVec3));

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

    // Of the grid that meshes with regular cells have. False where it has too
    // many: the grid of a large mesh is coarse, and walking the mesh's cells
    // finds the few that count sooner.
    static constexpr std::size_t MostGridCandidates = 64u;
    bool DirectCandidateTriangleSpan(
            const GmBoxAligned &query,
            OptimizedCpuStaticUniformGrid::CandidateSpan *result) const
            noexcept {
        return triangleGrid_.DirectCandidateSpan(query, result) &&
               result->size <= MostGridCandidates;
    }

    // For VisitOptimizedCpuTrianglesMeeting; none for a mesh without cells.
    const OptimizedCpuStaticMeshSiblingGroup *SiblingGroups(void) const
            noexcept {
        return siblingGroups_.data();
    }

    bool TriangleHierarchyView(
            OptimizedCpuStaticMeshTriangleHierarchyView *result) const
            noexcept {
        if (result == nullptr || sourceCells_ == nullptr ||
            sourceCellCount_ == 0u ||
            traversalDepths_.size() != sourceCellCount_ ||
            parentCells_.size() != sourceCellCount_ ||
            packetCells_.size() != sourceCellCount_) {
            return false;
        }
        result->cells = sourceCells_;
        result->depths = traversalDepths_.data();
        result->parents = parentCells_.data();
        result->packetCells = packetCells_.data();
        result->packetGroups = packetGroups_.empty()
                ? nullptr
                : packetGroups_.data();
        result->siblingGroups = siblingGroups_.data();
        result->count = sourceCellCount_;
        result->packetGroupCount = packetGroups_.size();
        result->maximumTraversalDepth = maximumTraversalDepth_;
        result->parentMargin = parentMargin_;
        result->slack = slack_;
        return true;
    }

    const OptimizedCpuStaticMeshDirectTrianglePosting &DirectTriangleAt(
            u32 postingIndex) const noexcept {
        return directTrianglePostings_[postingIndex];
    }

    // The game walks down the cells to a triangle's, so a box that only just
    // meets the triangle's own may miss one of those around it.
    bool ReachesDirectTriangle(
            const GmBoxAligned &query, u32 postingIndex) const noexcept {
        const GmBoxAligned &bounds =
                directTrianglePostings_[postingIndex].bounds;
        const auto deep = [&](float GmVec3::*axis) {
            constexpr float Roundings =
                    32.0f * std::numeric_limits<float>::epsilon();
            const float half = query.halfExtents.*axis;
            return std::fabs(bounds.center.*axis - query.center.*axis) +
                           parentMargin_ + Roundings * half <=
                   bounds.halfExtents.*axis + half;
        };
        return (deep(&GmVec3::x) && deep(&GmVec3::y) && deep(&GmVec3::z)) ||
               MeetsCellsAround(query, postingIndex);
    }

    std::size_t MaximumTraversalDepth(void) const noexcept {
        return maximumTraversalDepth_;
    }

private:
    friend struct OptimizedCpuStaticMeshTriangleSidecarTestAccess;

    bool MeetsCellsAround(
            const GmBoxAligned &query, u32 postingIndex) const noexcept;

    const GmSurfMesh *sourceMesh_ = nullptr;
    const GmVec3 *sourceVertices_ = nullptr;
    const GmSurfMeshTriangle *sourceTriangles_ = nullptr;
    const GmMeshOctreeCell *sourceCells_ = nullptr;
    std::size_t sourceVertexCount_ = 0u;
    std::size_t sourceTriangleCount_ = 0u;
    std::size_t sourceCellCount_ = 0u;
    std::size_t maximumTraversalDepth_ = 0u;
    float parentMargin_ = 0.0f;
    float slack_ = 0.0f;
    std::vector<std::uint8_t> traversalDepths_;
    std::vector<u32> parentCells_;
    std::vector<OptimizedCpuStaticMeshPacketCell> packetCells_;
    std::vector<OptimizedCpuStaticMeshPacketGroup> packetGroups_;
    std::vector<OptimizedCpuStaticMeshSiblingGroup> siblingGroups_;
    std::vector<OptimizedCpuStaticMeshTriangleData> triangles_;
    std::vector<OptimizedCpuStaticMeshTrianglePlane> planes_;
    std::vector<OptimizedCpuStaticMeshDirectTrianglePosting>
            directTrianglePostings_;
    // The cell of each.
    std::vector<u32> directTriangleCells_;
    OptimizedCpuStaticUniformGrid triangleGrid_;
};
