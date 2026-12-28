#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_NEAR_TRIANGLES_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_NEAR_TRIANGLES_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/core/gm_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet.h"

// The triangles of the static scene around the car, in the world's space, to
// find out which of them an ellipsoid of the car can touch at all. The exact
// collision then runs on those, with the arithmetic it always had.
//
// Why no contact gets lost: the exact collision only makes one if the center
// of the ellipsoid is in front of the triangle's plane, no farther than the
// ellipsoid reaches along the normal, and a point of the triangle (or of the
// line of one of its edges, within it) lies in the ellipsoid. All of that
// holds in the world's space too, up to the rounding on both ways: a few units
// in the last place of the coordinates for the mesh as a whole
// (OptimizedCpuNearMargins::mesh), and of those within the mesh for its points
// against each other, which also tilts narrow triangles (the slack of
// OptimizedCpuStaticMeshTrianglePlane). The tests here give way by many times
// that much, and are off for a transform that does not keep lengths and
// angles.
//
// The exact collision with a triangle that is hardly wider than the rounding
// takes a normal at any angle to its edges, and makes contacts far from it.
// Those only have to meet the box of the triangle's cell, which holds for more
// than what the ellipsoid touches (OptimizedCpuNearLooseness): no test here
// leaves such a triangle out.
struct OptimizedCpuNearTriangle {
    // Its box, with the margin.
    GmVec3 minimum{};
    GmVec3 maximum{};
    // Its plane: points with Dot(normal, point) == distance. The collision
    // only takes centers in front of it.
    GmVec3 normal{};
    float distance = 0.0f;
    float margin = 0.0f;
    u32 recordIndex = 0u;
    // In the hierarchy of the record's mesh; WholeRecord for a record whose
    // surface only the ordinary collision handles (its box is the record's).
    u32 cellIndex = 0u;

    static constexpr u32 WholeRecord = 0xffffffffu;
};

struct alignas(32) OptimizedCpuNearBoxes8 {
    std::array<float, 8u> minimumX;
    std::array<float, 8u> minimumY;
    std::array<float, 8u> minimumZ;
    std::array<float, 8u> maximumX;
    std::array<float, 8u> maximumY;
    std::array<float, 8u> maximumZ;
};

// How far off the exact collision with a mesh at some place can be.
struct OptimizedCpuNearMargins {
    // Of the mesh as a whole; 0 if its place is no rigid motion, which the
    // tests here do not allow for.
    float mesh = 0.0f;
    // Of its points against each other, per unit of distance; the distance is
    // that of the queries from the mesh's origin.
    float point = 0.0f;
    float reach = 0.0f;
};

// Triangles in the order of the records and of their meshes' cells, complete
// for every query inside the region.
class OptimizedCpuNearTriangleSet {
public:
    void Clear(void) noexcept;
    void Reset(const GmVec3 &minimum, const GmVec3 &maximum) noexcept;
    void Add(const OptimizedCpuNearTriangle &triangle);
    // The triangles of a mesh that meet the region. The query is a box around
    // the region in the mesh's space, with the margins; its half size is
    // another one for needles.
    void AddMesh(
            u32 recordIndex,
            const OptimizedCpuCertifiedStaticMeshPacket &mesh,
            const OptimizedCpuNearMargins &margins,
            const GmBoxAligned &query,
            const GmVec3 &needleQueryHalf);
    bool Covers(const GmVec3 &minimum, const GmVec3 &maximum) const noexcept;

    std::size_t Size(void) const noexcept { return triangles_.size(); }
    const OptimizedCpuNearTriangle *Triangles(void) const noexcept {
        return triangles_.data();
    }
    const OptimizedCpuNearBoxes8 *Boxes(void) const noexcept {
        return boxes_.data();
    }

private:
    bool available_ = false;
    GmVec3 minimum_{};
    GmVec3 maximum_{};
    std::vector<OptimizedCpuNearTriangle> triangles_;
    std::vector<OptimizedCpuNearBoxes8> boxes_;
};

// The ellipsoids of a packet, in the world's space.
struct alignas(32) OptimizedCpuNearLanes {
    // The x, y and z of each half axis.
    OptimizedCpuPacketFloatLanes axes[3u][3u];
    OptimizedCpuPacketFloatLanes minimum[3u];
    OptimizedCpuPacketFloatLanes maximum[3u];
    // The box around all of them.
    GmVec3 minimumOfAll;
    GmVec3 maximumOfAll;
    // How far any box that the ordinary collision takes of a lane reaches from
    // the lane's center, however the car is turned; 0 if all of them are the
    // lanes' own boxes, which OptimizedCpuNearRecordLooseness allows for.
    float boxReach;
};

// False if a lane's rotation is none, which the margins do not allow for.
bool PrepareOptimizedCpuNearLanes(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        OptimizedCpuNearLanes *lanes) noexcept;

// The triangles that a lane of the packet can touch, in order; returns how
// many. The output has room for Size() of them, the scratch for eight more.
std::size_t FindOptimizedCpuNearContacts(
        const OptimizedCpuNearTriangleSet &set,
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        const OptimizedCpuNearLanes &lanes,
        u32 *triangleIndices,
        OptimizedCpuPacketTriangle *contacts) noexcept;

// For queries in this region of the world.
OptimizedCpuNearMargins OptimizedCpuNearMarginsFor(
        const GmIso4 &meshIso,
        const GmVec3 &minimum,
        const GmVec3 &maximum) noexcept;

// The boxes that the ordinary collision takes of a turned ellipsoid are larger
// than what the ellipsoid reaches: up to sqrt(3) times in the mesh's space, and
// 3 times against a record, where it turns the box of its box. So they reach
// farther out than the region by these shares of half its size.
constexpr float OptimizedCpuNearLooseness = 0.74f;
constexpr float OptimizedCpuNearRecordLooseness = 2.01f;

// A record that only the ordinary collision handles. The room is what its
// queries reach farther out than the region on every axis.
OptimizedCpuNearTriangle MakeOptimizedCpuNearRecord(
        const GmBoxAligned &bounds,
        const GmVec3 &room,
        u32 recordIndex) noexcept;

#endif
