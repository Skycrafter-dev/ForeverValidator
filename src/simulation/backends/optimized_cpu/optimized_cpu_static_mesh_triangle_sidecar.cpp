#include "simulation/backends/optimized_cpu/optimized_cpu_static_mesh_triangle_sidecar.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

#if defined(__i386__) || defined(__x86_64__)
#include <xmmintrin.h>
#endif

#include "engine/physics/geometry/physics_tolerances.h"
#include "simulation/runtime/replay_deterministic_execution.h"

struct GmSurfMeshStaticInverseOptimizedCpuAccess {
    static const std::vector<GmVec3> &Vertices(const GmSurfMesh &mesh) {
        return mesh.vertices;
    }

    static const std::vector<GmSurfMeshTriangle> &Triangles(
            const GmSurfMesh &mesh) {
        return mesh.triangles;
    }

    static const std::vector<GmMeshOctreeCell> &OctreeCells(
            const GmSurfMesh &mesh) {
        return mesh.octreeCells;
    }
};

namespace {

class FloatingEnvironmentRestore final {
public:
    FloatingEnvironmentRestore() noexcept {
        if (std::fegetenv(&environment_) != 0) {
            return;
        }
#if defined(__i386__) || defined(__x86_64__)
        mxcsr_ = _mm_getcsr();
#endif
        captured_ = true;
    }

    ~FloatingEnvironmentRestore() {
        Restore();
    }

    bool Captured(void) const noexcept {
        return captured_;
    }

    bool Restore(void) noexcept {
        if (!captured_) {
            return false;
        }
        if (restored_) {
            return true;
        }
        bool success = std::fesetenv(&environment_) == 0;
#if defined(__i386__) || defined(__x86_64__)
        _mm_setcsr(mxcsr_);
        success = _mm_getcsr() == mxcsr_ && success;
#endif
        restored_ = success;
        return success;
    }

private:
    std::fenv_t environment_{};
#if defined(__i386__) || defined(__x86_64__)
    unsigned int mxcsr_ = 0u;
#endif
    bool captured_ = false;
    bool restored_ = false;
};

bool HasValidStaticMeshTopology(
        const std::vector<GmVec3> &vertices,
        const std::vector<GmSurfMeshTriangle> &triangles,
        const std::vector<GmMeshOctreeCell> &cells) {
    if (vertices.size() > std::numeric_limits<u32>::max() ||
        triangles.size() > std::numeric_limits<u32>::max() ||
        cells.size() > std::numeric_limits<u32>::max()) {
        return false;
    }
    for (const GmSurfMeshTriangle &triangle : triangles) {
        if (triangle.vertexIndex[0] >= vertices.size() ||
            triangle.vertexIndex[1] >= vertices.size() ||
            triangle.vertexIndex[2] >= vertices.size()) {
            return false;
        }
    }
    for (std::size_t cellIndex = 0u;
         cellIndex < cells.size();
         ++cellIndex) {
        const GmMeshOctreeCell &cell = cells[cellIndex];
        const u32 subtreeEntryCount = cell.SubtreeEntryCount();
        if (subtreeEntryCount == 0u ||
            subtreeEntryCount > cells.size() - cellIndex ||
            (cell.ContainsTriangle() &&
             cell.TriangleIndex() >= triangles.size())) {
            return false;
        }
    }
    return true;
}

bool BuildTraversalDepths(
        const GmMeshOctreeCell *cells,
        std::size_t count,
        std::vector<std::uint8_t> *depths,
        std::size_t *maximumDepth) noexcept {
    if (maximumDepth == nullptr) {
        return false;
    }
    if (count == 0u) {
        if (depths != nullptr) {
            depths->clear();
        }
        *maximumDepth = 0u;
        return true;
    }
    if (cells == nullptr ||
        cells[0u].ContainsTriangle() ||
        cells[0u].SubtreeEntryCount() != count) {
        return false;
    }
    try {
        std::vector<std::size_t> ends;
        ends.reserve(32u);
        std::vector<std::uint8_t> candidateDepths;
        if (depths != nullptr) {
            candidateDepths.resize(count);
        }
        std::size_t result = 0u;
        for (std::size_t cellIndex = 0u;
             cellIndex < count;
             ++cellIndex) {
            while (!ends.empty() && ends.back() == cellIndex) {
                ends.pop_back();
            }
            if (!ends.empty() && ends.back() < cellIndex) {
                return false;
            }
            if (ends.size() >
                std::numeric_limits<std::uint8_t>::max()) {
                return false;
            }
            if (depths != nullptr) {
                candidateDepths[cellIndex] =
                        static_cast<std::uint8_t>(ends.size());
            }

            const GmMeshOctreeCell &cell = cells[cellIndex];
            const std::size_t subtreeCount = cell.SubtreeEntryCount();
            if (cell.ContainsTriangle()) {
                if (subtreeCount != 1u) {
                    return false;
                }
                continue;
            }
            if (subtreeCount <= 1u || subtreeCount > count - cellIndex) {
                return false;
            }

            const std::size_t end = cellIndex + subtreeCount;
            if (!ends.empty() && end > ends.back()) {
                return false;
            }
            ends.push_back(end);
            if (result < ends.size()) {
                result = ends.size();
            }
        }
        while (!ends.empty() && ends.back() == count) {
            ends.pop_back();
        }
        if (!ends.empty()) {
            return false;
        }
        if (depths != nullptr) {
            *depths = std::move(candidateDepths);
        }
        *maximumDepth = result;
        return true;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

// How far a cell's box sticks out of its parents' at most, and room for the
// rounding of the tests with them.
float ParentMarginOf(
        const std::vector<GmMeshOctreeCell> &cells,
        const std::vector<std::uint8_t> &depths,
        std::size_t maximumDepth,
        double roundings) {
    struct Reach {
        double minimum[3u];
        double maximum[3u];
        double outside;
    };
    std::vector<Reach> path(maximumDepth + 1u);
    double farthest = 0.0;
    double outside = 0.0;
    for (std::size_t cellIndex = 0u; cellIndex < cells.size(); ++cellIndex) {
        const GmBoxAligned &bounds = cells[cellIndex].Bounds();
        const double center[3u] = {
            bounds.center.x, bounds.center.y, bounds.center.z};
        const double half[3u] = {
            bounds.halfExtents.x, bounds.halfExtents.y, bounds.halfExtents.z};
        const std::size_t depth = depths[cellIndex];
        Reach &reach = path[depth];
        reach.outside = 0.0;
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            reach.minimum[axis] = center[axis] - half[axis];
            reach.maximum[axis] = center[axis] + half[axis];
            farthest = std::max(
                    farthest, std::fabs(center[axis]) + half[axis]);
            if (!std::isfinite(center[axis]) || !std::isfinite(half[axis])) {
                return std::numeric_limits<float>::infinity();
            }
            if (depth != 0u) {
                const Reach &parent = path[depth - 1u];
                reach.outside = std::max(
                        {reach.outside,
                         parent.minimum[axis] - reach.minimum[axis],
                         reach.maximum[axis] - parent.maximum[axis]});
            }
        }
        if (depth != 0u) {
            reach.outside += path[depth - 1u].outside;
        }
        outside = std::max(outside, reach.outside);
    }
    constexpr double QueryReach = 16.0;
    return static_cast<float>(
            outside + (farthest + QueryReach) * roundings *
                    std::numeric_limits<float>::epsilon());
}

// How far a corner of the triangle sticks out of the box.
double FarthestOutside(
        const OptimizedCpuStaticMeshTriangleData &triangle,
        const GmBoxAligned &box) {
    double outside = 0.0;
    for (const GmVec3 &vertex : triangle.vertices) {
        const double ways[3u] = {
            std::fabs(static_cast<double>(vertex.x) - box.center.x) -
                    box.halfExtents.x,
            std::fabs(static_cast<double>(vertex.y) - box.center.y) -
                    box.halfExtents.y,
            std::fabs(static_cast<double>(vertex.z) - box.center.z) -
                    box.halfExtents.z,
        };
        for (const double way : ways) {
            if (!std::isfinite(way)) {
                return std::numeric_limits<double>::infinity();
            }
            outside = std::max(outside, way);
        }
    }
    return outside;
}

OptimizedCpuStaticMeshSphereTriangle SphereTriangleOf(
        const OptimizedCpuStaticMeshTriangleData &triangle,
        const GmBoxAligned &box) noexcept {
    using Rows = OptimizedCpuStaticMeshSphereTriangle;
    Rows result;
    const auto fill = [&result](std::size_t first, std::size_t place,
                                const GmVec3 &value) {
        result.rows[first][place] = value.x;
        result.rows[first + 1u][place] = value.y;
        result.rows[first + 2u][place] = value.z;
    };
    for (std::size_t edge = 0u; edge < 3u; ++edge) {
        fill(Rows::Starts, edge, triangle.vertices[edge]);
        fill(Rows::Normals, edge, triangle.edgeNormals[edge]);
    }
    fill(Rows::Starts, 3u, triangle.vertices[0u]);
    fill(Rows::Normals, 3u, triangle.normal);
    float (&center)[4u] = result.rows[Rows::BoxCenter];
    center[0u] = box.center.x;
    const u32 material = static_cast<u32>(triangle.material.Index()) << 16u;
    std::memcpy(&center[1u], &material, sizeof(material));
    center[2u] = box.center.y;
    center[3u] = box.center.z;
    float (&half)[4u] = result.rows[Rows::BoxHalf];
    half[0u] = box.halfExtents.x;
    half[1u] = std::numeric_limits<float>::max();
    half[2u] = box.halfExtents.y;
    half[3u] = box.halfExtents.z;
    return result;
}

std::vector<OptimizedCpuStaticMeshSiblingGroup> BuildSiblingGroups(
        const std::vector<GmMeshOctreeCell> &cells) {
    using Group = OptimizedCpuStaticMeshSiblingGroup;
    constexpr float Infinity = std::numeric_limits<float>::infinity();
    std::vector<Group> groups;
    // Where the number of each inner cell's first group belongs.
    std::vector<std::pair<std::size_t, std::size_t>> places(cells.size());
    for (std::size_t parent = 0u; parent < cells.size(); ++parent) {
        if (cells[parent].ContainsTriangle()) {
            continue;
        }
        if (parent != 0u) {
            const auto [group, lane] = places[parent];
            groups[group].indices[lane] = static_cast<u32>(groups.size());
        }
        const std::size_t end = parent + cells[parent].SubtreeEntryCount();
        std::size_t lane = Group::Width;
        for (std::size_t child = parent + 1u; child < end;
             child += cells[child].SubtreeEntryCount()) {
            const bool last =
                    child + cells[child].SubtreeEntryCount() == end;
            if (lane == Group::Width || (lane == Group::Width - 1u && !last)) {
                if (lane != Group::Width) {
                    Group &full = groups.back();
                    for (std::size_t axis = 0u; axis < 3u; ++axis) {
                        full.centers[axis][lane] = 0.0f;
                        full.halfExtents[axis][lane] = Infinity;
                    }
                    full.triangleIndices[lane] = Group::Inner;
                    full.indices[lane] = static_cast<u32>(groups.size());
                    full.lanes |= 1u << lane;
                }
                Group empty;
                for (std::size_t axis = 0u; axis < 3u; ++axis) {
                    empty.centers[axis].fill(0.0f);
                    empty.halfExtents[axis].fill(0.0f);
                }
                empty.triangleIndices.fill(Group::Inner);
                empty.indices.fill(0u);
                empty.lanes = 0u;
                groups.push_back(empty);
                lane = 0u;
            }
            Group &group = groups.back();
            group.lanes |= 1u << lane;
            const GmBoxAligned &bounds = cells[child].Bounds();
            group.centers[0u][lane] = bounds.center.x;
            group.centers[1u][lane] = bounds.center.y;
            group.centers[2u][lane] = bounds.center.z;
            group.halfExtents[0u][lane] = bounds.halfExtents.x;
            group.halfExtents[1u][lane] = bounds.halfExtents.y;
            group.halfExtents[2u][lane] = bounds.halfExtents.z;
            if (cells[child].ContainsTriangle()) {
                group.triangleIndices[lane] = cells[child].TriangleIndex();
                group.indices[lane] = static_cast<u32>(child);
            } else {
                places[child] = {groups.size() - 1u, lane};
            }
            ++lane;
        }
    }
    return groups;
}

OptimizedCpuStaticMeshTrianglePlane PlaneOf(
        const OptimizedCpuStaticMeshTriangleData &triangle) noexcept {
    struct Edge {
        double x, y, z;
        double SquaredLength(void) const noexcept {
            return x * x + y * y + z * z;
        }
    };
    const auto edge = [&](std::size_t from, std::size_t to) {
        const GmVec3 &start = triangle.vertices[from];
        const GmVec3 &end = triangle.vertices[to];
        return Edge{static_cast<double>(end.x) - start.x,
                    static_cast<double>(end.y) - start.y,
                    static_cast<double>(end.z) - start.z};
    };
    const Edge first = edge(0u, 1u);
    const Edge second = edge(0u, 2u);
    const Edge cross = {
        first.y * second.z - first.z * second.y,
        first.z * second.x - first.x * second.z,
        first.x * second.y - first.y * second.x,
    };
    const double area = std::sqrt(cross.SquaredLength());
    const auto [shortestSquared, longestSquared] = std::minmax(
            {first.SquaredLength(), second.SquaredLength(),
             edge(1u, 2u).SquaredLength()});
    const double longest = std::sqrt(longestSquared);
    // No car reaches farther from a triangle that it touches.
    constexpr double Reach = 8.0;
    constexpr double Unlimited = 1.0e8;
    OptimizedCpuStaticMeshTrianglePlane plane;
    plane.slack = static_cast<float>(Unlimited);
    if (0.0 < area) {
        plane.normal = {static_cast<float>(cross.x / area),
                        static_cast<float>(cross.y / area),
                        static_cast<float>(cross.z / area)};
        plane.slack = static_cast<float>(std::min(
                Unlimited, 1.0 + (longest + Reach) * longest / area));
        // A sphere takes the mesh's own normal instead, and the edges' normals
        // across it, but an edge shorter than this has none. What the normal
        // is off by moves its contacts away from the triangle, the more the
        // narrower it is.
        const double off = Edge{
                triangle.normal.x - cross.x / area,
                triangle.normal.y - cross.y / area,
                triangle.normal.z - cross.z / area}.SquaredLength();
        const double moved = 4.0 * std::sqrt(off) * (longest + Reach) *
                std::max(1.0, longestSquared / area);
        constexpr double Unnoticed = 0.00025;
        constexpr double Largest = 0.01;
        constexpr double ShortestSquared = 4.0 *
                static_cast<double>(
                        PhysicsTolerance::SurfaceDirectionLengthSquared);
        if (!(moved < Largest * (longest + Reach)) ||
            shortestSquared < ShortestSquared) {
            plane.slack = static_cast<float>(Unlimited);
        } else if (moved > Unnoticed) {
            // Queries reach a metre or more, and the margins allow for 16
            // roundings per metre.
            plane.slack = static_cast<float>(std::min(
                    Unlimited,
                    plane.slack +
                            moved / (16.0 *
                                     std::numeric_limits<float>::epsilon() *
                                     (1.0 + longest))));
        }
    }
    return plane;
}

}  // namespace

float OptimizedCpuRotationSkew(const GmMat3 &rotation) noexcept {
    const GmVec3 &x = rotation.basisX;
    const GmVec3 &y = rotation.basisY;
    const GmVec3 &z = rotation.basisZ;
    float skew = std::fabs(x.Dot(x) - 1.0f);
    skew = std::max(skew, std::fabs(y.Dot(y) - 1.0f));
    skew = std::max(skew, std::fabs(z.Dot(z) - 1.0f));
    skew = std::max(skew, std::fabs(x.Dot(y)));
    skew = std::max(skew, std::fabs(x.Dot(z)));
    skew = std::max(skew, std::fabs(y.Dot(z)));
    return x.Cross(y).Dot(z) > 0.0f ? skew
                                    : std::numeric_limits<float>::infinity();
}

float OptimizedCpuMeshPointMargin(
        const GmIso4 &meshIso, float extent) noexcept {
    const float skew = OptimizedCpuRotationSkew(meshIso.rotation);
    if (!(skew < OptimizedCpuRotationTolerance)) {
        return 0.0f;
    }
    // The collision's points in the mesh's and the ellipsoid's space are off
    // by a few roundings of the coordinates, stretched by the ellipsoid's
    // shape at worst.
    const float farthest = extent +
            std::max({std::fabs(meshIso.translation.x),
                      std::fabs(meshIso.translation.y),
                      std::fabs(meshIso.translation.z)});
    constexpr float Roundings = 128.0f;
    const float margin = 0.004f +
            farthest * (Roundings * std::numeric_limits<float>::epsilon() +
                      8.0f * skew);
    return margin < 0.5f ? margin : 0.0f;
}

bool MeasureOptimizedCpuStaticMeshTraversalDepth(
        const GmMeshOctreeCell *cells,
        std::size_t count,
        std::size_t *maximumDepth) noexcept {
    return BuildTraversalDepths(
            cells, count, nullptr, maximumDepth);
}

bool OptimizedCpuStaticMeshTriangleSidecar::TryBuild(
        const GmSurfMesh &mesh) noexcept {
    if (!tmnf::simulation::DeterministicExecutionScope::IsActive()) {
        Clear();
        return false;
    }

    FloatingEnvironmentRestore floatingEnvironment;
    if (!floatingEnvironment.Captured()) {
        Clear();
        return false;
    }

    try {
        const std::vector<GmVec3> &vertices =
                GmSurfMeshStaticInverseOptimizedCpuAccess::Vertices(mesh);
        const std::vector<GmSurfMeshTriangle> &triangles =
                GmSurfMeshStaticInverseOptimizedCpuAccess::Triangles(mesh);
        const std::vector<GmMeshOctreeCell> &cells =
                GmSurfMeshStaticInverseOptimizedCpuAccess::OctreeCells(mesh);
        if (!HasValidStaticMeshTopology(vertices, triangles, cells)) {
            Clear();
            return false;
        }
        std::vector<std::uint8_t> traversalDepths;
        std::size_t maximumTraversalDepth = 0u;
        if (!BuildTraversalDepths(
                    cells.data(),
                    cells.size(),
                    &traversalDepths,
                    &maximumTraversalDepth)) {
            Clear();
            return false;
        }

        OptimizedCpuStaticMeshTriangleSidecar rebuilt;
        rebuilt.sourceMesh_ = &mesh;
        rebuilt.sourceVertices_ = vertices.data();
        rebuilt.sourceTriangles_ = triangles.data();
        rebuilt.sourceCells_ = cells.data();
        rebuilt.sourceVertexCount_ = vertices.size();
        rebuilt.sourceTriangleCount_ = triangles.size();
        rebuilt.sourceCellCount_ = cells.size();
        rebuilt.maximumTraversalDepth_ = maximumTraversalDepth;
        rebuilt.parentMargin_ = ParentMarginOf(
                cells, traversalDepths, maximumTraversalDepth, 32.0);
        rebuilt.packetCells_.resize(cells.size());
        rebuilt.parentCells_.resize(cells.size());
        std::vector<u32> path(maximumTraversalDepth + 1u);
        for (std::size_t cellIndex = 0u;
             cellIndex < cells.size();
             ++cellIndex) {
            const GmMeshOctreeCell &source = cells[cellIndex];
            OptimizedCpuStaticMeshPacketCell &packet =
                    rebuilt.packetCells_[cellIndex];
            packet.bounds = source.Bounds();
            packet.subtreeEntryCount = source.SubtreeEntryCount();
            packet.depth = traversalDepths[cellIndex];
            path[packet.depth] = static_cast<u32>(cellIndex);
            rebuilt.parentCells_[cellIndex] =
                    path[packet.depth == 0u ? 0u : packet.depth - 1u];
            if (source.ContainsTriangle()) {
                packet.triangleIndex = source.TriangleIndex();
                packet.containsTriangle = 1u;
            }
        }
        if (triangles.size() > rebuilt.triangles_.max_size()) {
            Clear();
            return false;
        }
        rebuilt.triangles_.resize(triangles.size());
        rebuilt.planes_.resize(triangles.size());

        for (std::size_t triangleIndex = 0u;
             triangleIndex < triangles.size();
             ++triangleIndex) {
            const GmSurfMeshTriangle &source = triangles[triangleIndex];
            OptimizedCpuStaticMeshTriangleData &cached =
                    rebuilt.triangles_[triangleIndex];
            cached.vertices = {
                vertices[source.vertexIndex[0]],
                vertices[source.vertexIndex[1]],
                vertices[source.vertexIndex[2]],
            };
            cached.normal = source.normal;
            cached.material = source.material;
            rebuilt.planes_[triangleIndex] = PlaneOf(cached);
            rebuilt.slack_ = std::max(
                    rebuilt.slack_, rebuilt.planes_[triangleIndex].slack);
            for (u32 edgeIndex = 0u; edgeIndex < 3u; ++edgeIndex) {
                const u32 nextIndex = edgeIndex == 2u
                        ? 0u
                        : edgeIndex + 1u;
                cached.edgeDirections[edgeIndex] =
                        cached.vertices[nextIndex]
                                .SubtractForCollision(
                                        cached.vertices[edgeIndex])
                                .NormalizeForCollision(
                                        PhysicsTolerance::
                                                SurfaceDirectionLengthSquared);
                cached.edgeNormals[edgeIndex] =
                        cached.edgeDirections[edgeIndex].Cross(cached.normal);
            }
        }

        rebuilt.packetTriangles_.resize(cells.size());
        rebuilt.sphereTriangles_.resize(cells.size());
        double outside = 0.0;
        double farthestCorner = 0.0;
        double longestEdge = 0.0;
        for (std::size_t cellIndex = 0u;
             cellIndex < cells.size();
             ++cellIndex) {
            if (!cells[cellIndex].ContainsTriangle()) {
                continue;
            }
            const OptimizedCpuStaticMeshTriangleData &triangle =
                    rebuilt.triangles_[cells[cellIndex].TriangleIndex()];
            rebuilt.packetTriangles_[cellIndex] = {
                triangle.vertices,
                static_cast<u32>(triangle.material.Index()) << 16u,
                cells[cellIndex].Bounds(),
            };
            rebuilt.sphereTriangles_[cellIndex] =
                    SphereTriangleOf(triangle, cells[cellIndex].Bounds());
            outside = std::max(
                    outside,
                    FarthestOutside(triangle, cells[cellIndex].Bounds()));
            for (u32 corner = 0u; corner < 3u; ++corner) {
                const GmVec3 &from = triangle.vertices[corner];
                const GmVec3 &to = triangle.vertices[(corner + 1u) % 3u];
                const double x = from.x;
                const double y = from.y;
                const double z = from.z;
                farthestCorner = std::max(farthestCorner, std::hypot(x, y, z));
                longestEdge = std::max(
                        longestEdge, std::hypot(to.x - x, to.y - y, to.z - z));
            }
        }
        // What the collision and the tests round, with u half of the epsilon.
        //
        // The collision brings a corner v to the lane's axes as R^T v - R^T T,
        // T being the lane's place in the mesh and R its rotation there, both as
        // the tests have them. Each part of the two products is a sum of three,
        // and their factors and the whole are scaled by the inverse radius, which
        // is 4 u of the sum of the sizes at most, together 4 sqrt(3) u |v|
        // and 4 sqrt(3) u |T| in length. The difference takes one u of its
        // length more. That the inverse radius itself is rounded stretches all of
        // the lane alike, by u. T is no farther than the farthest corner and the
        // radius. So the corner is off by 16 u of the farthest corner's
        // distance, and as turning back is no longer, so is each coordinate.
        //
        // The distance of the plane is that of a corner no farther from the lane
        // than the longest edge and the radius, off by 3 sqrt(3) u of it.
        //
        // The tests' sums round twice, by u of the boxes' sizes. What is off by
        // some u of the radius is less than the room for rotations has to spare
        // (OptimizedCpuPacketTurnSkew).
        rebuilt.pointMargin_ =
                static_cast<float>(
                        outside * 1.001 +
                        (8.0 * farthestCorner + 3.0 * longestEdge) *
                                std::numeric_limits<float>::epsilon()) +
                ParentMarginOf(cells, traversalDepths, maximumTraversalDepth,
                               2.0);

        rebuilt.siblingGroups_ = BuildSiblingGroups(cells);
        std::vector<OptimizedCpuNearBoxTree::Entry> nearBoxes;
        for (std::size_t cellIndex = 0u;
             cellIndex < cells.size();
             ++cellIndex) {
            if (cells[cellIndex].ContainsTriangle()) {
                const u32 triangleIndex = cells[cellIndex].TriangleIndex();
                const OptimizedCpuStaticMeshTrianglePlane &plane =
                        rebuilt.planes_[triangleIndex];
                rebuilt.nearTriangles_.push_back({
                    rebuilt.triangles_[triangleIndex].vertices,
                    plane,
                    static_cast<u32>(cellIndex),
                });
                nearBoxes.push_back({
                    cells[cellIndex].Bounds(),
                    plane.slack > OptimizedCpuOrdinarySlack,
                });
            }
        }
        rebuilt.nearTree_.Build(nearBoxes);

        *this = std::move(rebuilt);
        if (!floatingEnvironment.Restore()) {
            Clear();
            return false;
        }
        return true;
    } catch (const std::bad_alloc &) {
        Clear();
        return false;
    }
}

void OptimizedCpuStaticMeshTriangleSidecar::Clear(void) noexcept {
    sourceMesh_ = nullptr;
    sourceVertices_ = nullptr;
    sourceTriangles_ = nullptr;
    sourceCells_ = nullptr;
    sourceVertexCount_ = 0u;
    sourceTriangleCount_ = 0u;
    sourceCellCount_ = 0u;
    maximumTraversalDepth_ = 0u;
    parentMargin_ = 0.0f;
    pointMargin_ = 0.0f;
    slack_ = 0.0f;
    parentCells_.clear();
    packetCells_.clear();
    packetTriangles_.clear();
    sphereTriangles_.clear();
    siblingGroups_.clear();
    nearTree_.Clear();
    nearTriangles_.clear();
    triangles_.clear();
    planes_.clear();
}

bool OptimizedCpuStaticMeshTriangleSidecar::IsFor(
        const GmSurfMesh &mesh) const noexcept {
    const std::vector<GmVec3> &vertices =
            GmSurfMeshStaticInverseOptimizedCpuAccess::Vertices(mesh);
    const std::vector<GmSurfMeshTriangle> &triangles =
            GmSurfMeshStaticInverseOptimizedCpuAccess::Triangles(mesh);
    const std::vector<GmMeshOctreeCell> &cells =
            GmSurfMeshStaticInverseOptimizedCpuAccess::OctreeCells(mesh);
    return sourceMesh_ == &mesh &&
           sourceVertices_ == vertices.data() &&
           sourceTriangles_ == triangles.data() &&
           sourceCells_ == cells.data() &&
           sourceVertexCount_ == vertices.size() &&
           sourceTriangleCount_ == triangles.size() &&
           sourceCellCount_ == cells.size() &&
           packetCells_.size() == cells.size() &&
           triangles_.size() == triangles.size();
}
