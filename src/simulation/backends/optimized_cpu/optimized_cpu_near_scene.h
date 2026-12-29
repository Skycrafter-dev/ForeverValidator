#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_NEAR_SCENE_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_NEAR_SCENE_H

// The static surfaces of a group, to collect the triangles around the car
// without a look at the records and meshes that have none there.
//
// The records' own boxes meet the region far more often than their triangles do,
// widened as they have to be for the ordinary collision. Here a mesh has a box in
// the world around its triangles, with the margins that the search gives them, in
// a tree of eight at a time; only what has to be looked at by the ordinary
// collision is asked for from farther out. What the search takes of a mesh lies
// in two cache lines, and all found meshes are walked at once, level by level, so
// that their memory is on its way together.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/core/gm_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_branch_hints.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_boxes.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles.h"

struct alignas(64) OptimizedCpuNearSceneMesh {
    GmIso4 iso;
    // Without groups the record is one that only the ordinary collision handles.
    OptimizedCpuNearBoxLevels tree;
    const OptimizedCpuStaticMeshNearTriangle *triangles;
    u32 recordIndex;
    // OptimizedCpuRotationSkew of its place.
    float skew;
    // The largest slack of its triangles.
    float slack;
    // The sum of its half size's axes.
    float size;
};
static_assert(sizeof(OptimizedCpuNearSceneMesh) == 128u);

// Down the tree of one of the found meshes.
struct alignas(16) OptimizedCpuNearWalk {
    // The upper ends of the query in the tree's steps in the low halves and the
    // lower ones' negatives in the high halves, by axis; the fourth is not used.
    std::array<std::int32_t, 4u> ends;
    std::array<std::int32_t, 4u> needleEnds;
    OptimizedCpuNearMargins margins;
    // The groups to look at, then the triangles, in the list of numbers.
    u32 first;
    u32 count;
    // How many levels are left.
    u32 levels;
};

// Puts the numbers of the boxes that meet the query first in the list, in order,
// and returns how many they are. The list grows as needed. The needles are
// those that meet a query of another half size around the same center. The
// targets are what the search goes on to by these numbers, to have it on its way
// to the cache.
//
// Eight-lane packet code, as the next: there are none where
// PrepareOptimizedCpuNearLanes says that it is not available.
FV_TICK_CALL std::size_t FindOptimizedCpuNearBoxes(
        const OptimizedCpuNearBoxTree &tree,
        const GmBoxAligned &query,
        const GmVec3 &needleHalfExtents,
        const void *targets,
        std::size_t targetSize,
        std::vector<u32> *numbers);

// Walks these meshes for the triangles that meet the region. Of a mesh without a
// tree the walk says that there are none.
FV_TICK_CALL void WalkOptimizedCpuNearMeshes(
        const OptimizedCpuNearSceneMesh *meshes,
        const u32 *meshNumbers,
        std::size_t count,
        const GmVec3 &minimum,
        const GmVec3 &maximum,
        const GmBoxAligned &region,
        OptimizedCpuNearWalk *walks,
        std::vector<u32> *numbers);

class OptimizedCpuNearScene {
public:
    // Of the records whose entry in the second list is not zero.
    template <typename Records>
    void Build(const Records &records,
               const std::vector<unsigned char> &collides,
               const std::vector<OptimizedCpuCertifiedStaticMeshPacket> &meshes) {
        std::vector<Surface> surfaces;
        for (std::size_t index = 0u; index < records.size(); ++index) {
            if (collides[index] != 0u) {
                surfaces.push_back({static_cast<u32>(index),
                                    records[index].Bounds()});
            }
        }
        Build(surfaces, meshes);
    }
    void Clear(void) noexcept;

    // The boxes are made for regions up to a size. For a larger one the caller
    // has to name the records.
    static bool IsFor(const GmBoxAligned &region) noexcept;

    // Adds the triangles that meet the region from the minimum to the maximum,
    // in the order of the records. The other box is a little larger, and the
    // room is what the ordinary collision's boxes reach farther out than that.
    template <typename Records>
    void Collect(const GmVec3 &minimum,
                 const GmVec3 &maximum,
                 const GmBoxAligned &region,
                 const GmVec3 &room,
                 const Records &records,
                 OptimizedCpuNearTriangleSet *set) const {
        Add(Find(region, room), minimum, maximum, region, room, records, set);
    }
    // The same among these records, which are in order.
    template <typename Records>
    void CollectFrom(const std::vector<u32> &recordIndices,
                     const GmVec3 &minimum,
                     const GmVec3 &maximum,
                     const GmBoxAligned &region,
                     const GmVec3 &room,
                     const Records &records,
                     OptimizedCpuNearTriangleSet *set) const {
        Add(NumbersOf(recordIndices), minimum, maximum, region, room, records,
            set);
    }

private:
    struct Surface {
        u32 recordIndex;
        GmBoxAligned bounds;
    };

    void Build(const std::vector<Surface> &surfaces,
               const std::vector<OptimizedCpuCertifiedStaticMeshPacket> &meshes);
    // These put the numbers of the meshes and records to add in order in the
    // list, and return how many they are.
    FV_TICK_CALL
    std::size_t Find(const GmBoxAligned &region, const GmVec3 &room) const;
    std::size_t NumbersOf(const std::vector<u32> &recordIndices) const;

    template <typename Records>
    FV_TICK_CALL
    void Add(std::size_t count,
             const GmVec3 &minimum,
             const GmVec3 &maximum,
             const GmBoxAligned &region,
             const GmVec3 &room,
             const Records &records,
             OptimizedCpuNearTriangleSet *set) const {
        if (walks_.size() < count) {
            MakeOptimizedCpuNearListLonger(&walks_, count);
        }
        WalkOptimizedCpuNearMeshes(meshes_.data(), numbers_.data(), count,
                                   minimum, maximum, region, walks_.data(),
                                   &walkNumbers_);
        for (std::size_t index = 0u; index < count; ++index) {
            const OptimizedCpuNearSceneMesh &mesh = meshes_[numbers_[index]];
            const OptimizedCpuNearWalk &walk = walks_[index];
            if (mesh.tree.groups == nullptr) {
                set->AddRecord(records[mesh.recordIndex].Bounds(), room,
                               mesh.recordIndex);
            } else if (walk.count != 0u) {
                set->AddTriangles(mesh.recordIndex, mesh.iso, mesh.triangles,
                                  walkNumbers_.data() + walk.first, walk.count,
                                  walk.margins);
            }
        }
    }

    // By record. The tree's needles are the records that are asked for from
    // farther out.
    OptimizedCpuNearBoxTree tree_;
    // Some of them from as far as the ordinary collision may.
    bool asksFarOut_ = false;
    std::vector<OptimizedCpuNearSceneMesh> meshes_;
    mutable std::vector<u32> numbers_;
    mutable std::vector<OptimizedCpuNearWalk> walks_;
    mutable std::vector<u32> walkNumbers_;
};

#endif
