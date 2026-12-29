#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "engine/physics/geometry/gm_surface.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_box_parents.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_bvh.h"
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
    // How much farther off than its points the plane can be within reach of
    // the triangle: narrow triangles tilt with the rounding of their points.
    float slack = 0.0f;
};

// How far a rotation's columns may be from unit length and right angles.
inline constexpr float OptimizedCpuRotationTolerance = 2.0e-4f;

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

struct OptimizedCpuStaticMeshTriangleHierarchyView {
    const GmMeshOctreeCell *cells = nullptr;
    const std::uint8_t *depths = nullptr;
    const OptimizedCpuStaticMeshPacketCell *packetCells = nullptr;
    const OptimizedCpuStaticMeshPacketGroup *packetGroups = nullptr;
    std::size_t count = 0u;
    std::size_t packetGroupCount = 0u;
    std::size_t maximumTraversalDepth = 0u;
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

    // The span is valid until this thread's next query, of any mesh.
    bool DirectCandidateTriangleSpan(
            const GmBoxAligned &query,
            OptimizedCpuStaticUniformGrid::CandidateSpan *result) const
            noexcept {
        return triangleGrid_.DirectCandidateSpan(query, result) ||
               (triangleBvh_.IsAvailable() &&
                triangleBvh_.CandidateSpanFor(
                        OptimizedCpuBoxWithRoundingRoom(query),
                        ThreadScratch(), result));
    }

    // Whether the query meets the box of a candidate's cell and all those
    // around it.
    bool ReachesDirectTriangle(
            const GmBoxAligned &query, u32 postingIndex) const noexcept {
        return forevervalidator::simulation::OptimizedCpuStaticBoundsOverlap(
                       query, directTrianglePostings_[postingIndex].bounds) &&
               cellParents_.AllMeet(
                       query, sourceCells_, directTriangleCells_[postingIndex]);
    }

    bool TriangleHierarchyView(
            OptimizedCpuStaticMeshTriangleHierarchyView *result) const
            noexcept {
        if (result == nullptr || sourceCells_ == nullptr ||
            sourceCellCount_ == 0u ||
            traversalDepths_.size() != sourceCellCount_ ||
            packetCells_.size() != sourceCellCount_) {
            return false;
        }
        result->cells = sourceCells_;
        result->depths = traversalDepths_.data();
        result->packetCells = packetCells_.data();
        result->packetGroups = packetGroups_.empty()
                ? nullptr
                : packetGroups_.data();
        result->count = sourceCellCount_;
        result->packetGroupCount = packetGroups_.size();
        result->maximumTraversalDepth = maximumTraversalDepth_;
        return true;
    }

    const OptimizedCpuStaticMeshDirectTrianglePosting &DirectTriangleAt(
            u32 postingIndex) const noexcept {
        return directTrianglePostings_[postingIndex];
    }

    std::size_t DirectTriangleCount(void) const noexcept {
        return directTrianglePostings_.size();
    }

    std::size_t MaximumTraversalDepth(void) const noexcept {
        return maximumTraversalDepth_;
    }

private:
    friend struct OptimizedCpuStaticMeshTriangleSidecarTestAccess;

    static OptimizedCpuStaticBvh::Scratch &ThreadScratch(void) noexcept;

    const GmSurfMesh *sourceMesh_ = nullptr;
    const GmVec3 *sourceVertices_ = nullptr;
    const GmSurfMeshTriangle *sourceTriangles_ = nullptr;
    const GmMeshOctreeCell *sourceCells_ = nullptr;
    std::size_t sourceVertexCount_ = 0u;
    std::size_t sourceTriangleCount_ = 0u;
    std::size_t sourceCellCount_ = 0u;
    std::size_t maximumTraversalDepth_ = 0u;
    std::vector<std::uint8_t> traversalDepths_;
    std::vector<OptimizedCpuStaticMeshPacketCell> packetCells_;
    std::vector<OptimizedCpuStaticMeshPacketGroup> packetGroups_;
    std::vector<OptimizedCpuStaticMeshTriangleData> triangles_;
    std::vector<OptimizedCpuStaticMeshTrianglePlane> planes_;
    std::vector<OptimizedCpuStaticMeshDirectTrianglePosting>
            directTrianglePostings_;
    std::vector<u32> directTriangleCells_;
    OptimizedCpuBoxParents<GmMeshOctreeCell> cellParents_;
    OptimizedCpuStaticUniformGrid triangleGrid_;
    OptimizedCpuStaticBvh triangleBvh_;
};
