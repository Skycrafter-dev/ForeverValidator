#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_scene.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

#include "simulation/backends/optimized_cpu/optimized_cpu_static_mesh_triangle_sidecar.h"

namespace {

// Of a region's half size, all axes together; the boxes are made for no more.
constexpr double LargestRegion = 48.0;
// A walk down a mesh from a region this far away finds nothing: a query reaches
// less than twice sqrt(3) times the region's half size from its middle.
constexpr double FarAway = 400.0;
// Of a region, the farthest that a walk looks for a needle
// (OptimizedCpuNearLooseness, and one more unit of length for the margin).
constexpr float NeedleReach = 1.0f + OptimizedCpuNearLooseness + 0.01f;
// What placing the triangles calls tilted so much that they may be touched from
// anywhere.
constexpr double LargestTilt = 8.0;

// Around the triangles of a mesh and their cells, in its own space.
OptimizedCpuNearBoxTree::Extent MeshExtentOf(
        const OptimizedCpuStaticMeshTriangleSidecar &mesh) {
    OptimizedCpuNearBoxTree::Extent extent = mesh.NearTree().Around();
    for (std::size_t index = 0u; index < mesh.NearTriangleCount(); ++index) {
        for (const GmVec3 &vertex : mesh.NearTriangles()[index].vertices) {
            const double values[3u] = {vertex.x, vertex.y, vertex.z};
            for (std::size_t axis = 0u; axis < 3u; ++axis) {
                if (std::isfinite(values[axis])) {
                    extent.minimum[axis] =
                            std::min(extent.minimum[axis], values[axis]);
                    extent.maximum[axis] =
                            std::max(extent.maximum[axis], values[axis]);
                } else {
                    extent.minimum[axis] =
                            -std::numeric_limits<double>::infinity();
                    extent.maximum[axis] =
                            std::numeric_limits<double>::infinity();
                }
            }
        }
    }
    return extent;
}

// A box in the world that every region meets for which the search would take a
// triangle of this mesh.
//
// The search widens a triangle's box by its margin, which grows with the way
// from the region to the mesh's origin. At a distance g from the mesh's box that
// way is no longer than to the box's farthest corner, twice the region and g on
// each axis, so the margin is no larger than one of a region at the box, and a
// share of g. Both boxes meet only if g is no larger than the margin, which gives
// the largest g.
//
// With a triangle so narrow that the margin has no end it is only the box that a
// query has to meet for a walk down the mesh to find something. The query is no
// larger than NeedleReach times the region if the mesh is turned by quarters.
enum class WorldBox { Search, Walk, None };
WorldBox FindWorldBox(const OptimizedCpuNearBoxTree::Extent &mesh,
                      const GmIso4 &iso,
                      double skew,
                      double slack,
                      GmBoxAligned *result) {
    const double rows[3u][3u] = {
        {iso.rotation.basisX.x, iso.rotation.basisY.x, iso.rotation.basisZ.x},
        {iso.rotation.basisX.y, iso.rotation.basisY.y, iso.rotation.basisZ.y},
        {iso.rotation.basisX.z, iso.rotation.basisY.z, iso.rotation.basisZ.z},
    };
    const double origin[3u] = {
        iso.translation.x, iso.translation.y, iso.translation.z};
    double center[3u];
    double half[3u];
    double farthest = 0.0;
    double farthestOrigin = 0.0;
    double reach = 2.0 * LargestRegion;
    double size = 0.0;
    bool isTurnedByQuarters = true;
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        center[axis] = origin[axis];
        half[axis] = 0.0;
        isTurnedByQuarters = isTurnedByQuarters &&
                std::fabs(rows[axis][0u]) + std::fabs(rows[axis][1u]) +
                                std::fabs(rows[axis][2u]) <
                        1.0001;
        for (std::size_t from = 0u; from < 3u; ++from) {
            center[axis] += rows[axis][from] *
                    (mesh.minimum[from] + mesh.maximum[from]) * 0.5;
            half[axis] += std::fabs(rows[axis][from]) *
                    (mesh.maximum[from] - mesh.minimum[from]) * 0.5;
        }
        farthest = std::max(farthest, std::fabs(center[axis]) + half[axis]);
        if (!(std::fabs(center[axis]) + half[axis] < 1.0e6)) {
            return WorldBox::None;
        }
        farthestOrigin = std::max(farthestOrigin, std::fabs(origin[axis]));
        reach += std::fabs(center[axis] - origin[axis]) + half[axis];
        size += 2.0 * half[axis];
    }
    // The constants of OptimizedCpuNearMarginsOf.
    constexpr double Point = 16.0 * std::numeric_limits<float>::epsilon();
    const double margin = 0.0005 +
            Point * (farthest + 2.0 * LargestRegion + farthestOrigin) +
            8.0 * skew * reach + Point * slack * (reach + size);
    const double share = Point + 3.0 * (8.0 * skew + Point * slack);
    const double tiltFarAway =
            Point * slack * (reach + 3.0 * FarAway + size);
    // The rest is for the roundings of the comparisons.
    double wider = 0.01 + 4.0 * Point * (farthest + 2.0 * LargestRegion);
    WorldBox kind = WorldBox::Walk;
    if (share < 0.5 && tiltFarAway < 0.9 * LargestTilt) {
        wider += 1.01 * margin / (1.0 - share);
        kind = WorldBox::Search;
    } else if (!isTurnedByQuarters) {
        return WorldBox::None;
    }
    *result = {{static_cast<float>(center[0u]), static_cast<float>(center[1u]),
                static_cast<float>(center[2u])},
               {static_cast<float>(half[0u] + wider),
                static_cast<float>(half[1u] + wider),
                static_cast<float>(half[2u] + wider)}};
    return kind;
}

// The record's own box, with room for the rounding of a comparison.
GmBoxAligned Widened(GmBoxAligned bounds) {
    const auto widen = [](float center, float &half) {
        constexpr float Roundings = 32.0f;
        half += Roundings * std::numeric_limits<float>::epsilon() *
                (std::fabs(center) + std::fabs(half));
    };
    widen(bounds.center.x, bounds.halfExtents.x);
    widen(bounds.center.y, bounds.halfExtents.y);
    widen(bounds.center.z, bounds.halfExtents.z);
    return bounds;
}

}  // namespace

void OptimizedCpuNearScene::Build(
        const std::vector<Surface> &surfaces,
        const std::vector<OptimizedCpuCertifiedStaticMeshPacket> &meshes) {
    Clear();
    std::unordered_map<const OptimizedCpuStaticMeshTriangleSidecar *,
                       OptimizedCpuNearBoxTree::Extent>
            extents;
    std::vector<OptimizedCpuNearBoxTree::Entry> entries;
    entries.reserve(surfaces.size());
    meshes_.reserve(surfaces.size());
    for (const Surface &surface : surfaces) {
        const OptimizedCpuCertifiedStaticMeshPacket &mesh =
                meshes[surface.recordIndex];
        OptimizedCpuNearSceneMesh place{};
        place.recordIndex = surface.recordIndex;
        const GmVec3 anywhere = {0.0f, 0.0f, 0.0f};
        // The same question as for any region.
        if (!mesh.IsAvailable() ||
            OptimizedCpuNearMarginsFor(mesh.meshIso, anywhere, anywhere).mesh ==
                    0.0f) {
            entries.push_back({Widened(surface.bounds), true});
            meshes_.push_back(place);
            asksFarOut_ = true;
            continue;
        }
        place.tree = mesh.triangles->NearTree().Levels();
        if (place.tree.levelCount == 0u) {
            continue;
        }
        auto extent = extents.find(mesh.triangles);
        if (extent == extents.end()) {
            extent = extents.emplace(mesh.triangles,
                                     MeshExtentOf(*mesh.triangles))
                             .first;
        }
        place.iso = mesh.meshIso;
        place.triangles = mesh.triangles->NearTriangles();
        place.skew = OptimizedCpuRotationSkew(mesh.meshIso.rotation);
        place.slack = mesh.hierarchy.slack;
        const GmVec3 &size = mesh.hierarchy.packetCells->bounds.halfExtents;
        place.size = size.x + size.y + size.z;
        GmBoxAligned worldBox;
        const WorldBox kind = FindWorldBox(extent->second, mesh.meshIso,
                                           place.skew, place.slack, &worldBox);
        if (kind == WorldBox::None) {
            worldBox = Widened(surface.bounds);
            asksFarOut_ = true;
        }
        entries.push_back({worldBox, kind != WorldBox::Search});
        meshes_.push_back(place);
    }
    tree_.Build(entries);
}

void OptimizedCpuNearScene::Clear(void) noexcept {
    tree_.Clear();
    asksFarOut_ = false;
    meshes_.clear();
}

bool OptimizedCpuNearScene::IsFor(const GmBoxAligned &region) noexcept {
    const GmVec3 &half = region.halfExtents;
    return half.x + half.y + half.z <= static_cast<float>(LargestRegion);
}

std::size_t OptimizedCpuNearScene::Find(
        const GmBoxAligned &region, const GmVec3 &room) const {
    const GmVec3 &half = region.halfExtents;
    return FindOptimizedCpuNearBoxes(
            tree_, region,
            asksFarOut_ ? GmVec3{half.x + room.x, half.y + room.y, half.z + room.z}
                        : GmVec3{NeedleReach * half.x + 1.0f,
                                 NeedleReach * half.y + 1.0f,
                                 NeedleReach * half.z + 1.0f},
            meshes_.data(), sizeof(OptimizedCpuNearSceneMesh), &numbers_);
}

std::size_t OptimizedCpuNearScene::NumbersOf(
        const std::vector<u32> &recordIndices) const {
    numbers_.clear();
    auto place = meshes_.begin();
    for (const u32 recordIndex : recordIndices) {
        place = std::lower_bound(
                place, meshes_.end(), recordIndex,
                [](const OptimizedCpuNearSceneMesh &mesh, u32 index) {
                    return mesh.recordIndex < index;
                });
        if (place != meshes_.end() && place->recordIndex == recordIndex) {
            numbers_.push_back(static_cast<u32>(place - meshes_.begin()));
        }
    }
    return numbers_.size();
}
