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
//
// All of it is about one triangle, relative to the region's middle.
struct alignas(64) OptimizedCpuNearFace {
    // For cellIndex: a record whose surface only the ordinary collision
    // handles. Its box is the record's.
    static constexpr u32 WholeRecord = 0xffffffffu;

    // By axis: the box's lower end in the low half, its upper end's negative in
    // the high half, in steps and rounded outward.
    std::array<std::int32_t, 3u> ends;
    u32 recordIndex;
    // The normal, and the plane's distance with the margin. The collision only
    // takes centers in front of the plane.
    std::array<float, 4u> plane;
    // xx, yy, 2xy, 2xz and 2yz of the normal.
    std::array<float, 5u> products;
    // How far behind the plane with the margin a center may be: twice that.
    float behind;
    // In the hierarchy of the record's mesh.
    u32 cellIndex;
    u32 unused;
    // Across each edge in the plane, out of the triangle, and as far as the
    // triangle reaches that way, with the margin; all zero for an edge without
    // a length.
    std::array<std::array<float, 4u>, 3u> edges;
    std::array<float, 4u> unusedToo;
};
static_assert(sizeof(OptimizedCpuNearFace) == 128u);

// Triangles in the order of the records and of their meshes' cells, relative to
// the middle of a region. Among them are places without one, whose box nothing
// meets.
struct OptimizedCpuNearFaces {
    // The region reaches this many steps from its middle.
    static constexpr float FarthestStep = 32000.0f;
    // Of an empty place on an axis: beyond every lane's.
    static constexpr std::int32_t EmptyEnds = 0x7ff07ff0;
    // For what may be touched from anywhere.
    static constexpr float BehindEverything = 2.0e6f;

    // The upper bytes of the ends, by their half and then by axis, each in a
    // row of its own.
    std::int8_t *ScanEnds(std::size_t row) noexcept {
        return scan.data()->data() + room * row;
    }
    const std::int8_t *ScanEnds(std::size_t row) const noexcept {
        return scan.data()->data() + room * row;
    }

    struct alignas(64) SixtyFourEnds : std::array<std::int8_t, 64u> {};
    std::vector<OptimizedCpuNearFace> faces;
    std::vector<SixtyFourEnds> scan;
    std::size_t room = 0u;
    std::size_t size = 0u;
    std::array<float, 3u> middle{};
    std::array<float, 3u> steps{};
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

// The triangles that meet a region of the world, complete for every query inside
// it.
class OptimizedCpuNearTriangleSet {
public:
    void Clear(void) noexcept;
    void Reset(const GmVec3 &minimum, const GmVec3 &maximum) noexcept;
    // A record that only the ordinary collision handles. The room is what its
    // queries reach farther out than the region on every axis.
    void AddRecord(const GmBoxAligned &bounds,
                   const GmVec3 &room,
                   u32 recordIndex);
    // Another one after each Clear and Reset.
    u32 Revision(void) const noexcept { return revision_; }
    const GmVec3 &Minimum(void) const noexcept { return minimum_; }
    const GmVec3 &Maximum(void) const noexcept { return maximum_; }
    // Those of these triangles of a mesh that meet the region.
    void AddTriangles(
            u32 recordIndex,
            const GmIso4 &meshIso,
            const OptimizedCpuStaticMeshNearTriangle *triangles,
            const u32 *numbers,
            std::size_t count,
            const OptimizedCpuNearMargins &margins);
    bool Covers(const GmVec3 &minimum, const GmVec3 &maximum) const noexcept;

    std::size_t Size(void) const noexcept { return found_.size; }
    const OptimizedCpuNearFaces &Faces(void) const noexcept { return found_; }

private:
    void MakeRoomFor(std::size_t count);
    // After the last triangle.
    void Close(void) noexcept;

    bool available_ = false;
    u32 revision_ = 0u;
    GmVec3 minimum_{};
    GmVec3 maximum_{};
    OptimizedCpuNearFaces found_;
};

// The ellipsoids of a packet, in the world's space.
struct alignas(32) OptimizedCpuNearLanes {
    // The sum of the squares of the half axes h, h times its transposed: xx - zz,
    // yy - zz, xy, xz, yz, and zz with some room. With them each reaches along
    // a unit vector n no farther than the root of
    //     nx^2 (xx - zz) + ny^2 (yy - zz) +
    //     2 nx ny xy + 2 nx nz xz + 2 ny nz yz + zz.
    OptimizedCpuPacketFloatLanes shape[6u];
    // Of the longest radius, with some room.
    OptimizedCpuPacketFloatLanes longestSquare;
    OptimizedCpuPacketFloatLanes minimum[3u];
    OptimizedCpuPacketFloatLanes maximum[3u];
    // The box around all of them, each corner with a fourth value in a place for
    // a vector register: nothing of use, and boxReach.
    GmVec3 minimumOfAll;
    float unused;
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

// The eight ellipsoids of a Stadium car, each a leaf of one tree: their places
// in it and its own place. The leaves mostly just move against it, and what
// depends on how they are turned stays from pass to pass.
struct alignas(32) OptimizedCpuNearStar {
    // The axes of the tree and its origin in the world; the fourth of each means
    // nothing.
    float root[4u][4u];
    std::array<const GmIso4 *, 8u> places;
    // The leaves that are where the tree is; their places are not used.
    std::uint32_t atRoot = 0u;

    // Of the leaves' turns, as they were when they were last taken: the first
    // eight values of each place, and by the leaf's axis and the tree's.
    bool areTaken = false;
    // They are rotations.
    bool areAllowed = false;
    // The leaves that are turned against the tree, and whether all of them are
    // turned the same way.
    std::uint32_t turned = 0u;
    bool areTurnedAlike = false;
    // Set from the start: a search compares with them before it knows.
    OptimizedCpuPacketFloatLanes taken[8u]{};
    OptimizedCpuPacketFloatLanes turns[3u][3u]{};
};

// The leaves' places in the world, bit for bit as the ordinary collision makes
// them, and all of the lanes. False as above.
bool PlaceOptimizedCpuNearStar(
        OptimizedCpuNearStar *star,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared,
        OptimizedCpuNearLanes *lanes) noexcept;

// The triangles that a lane of the packet can touch, in order; returns how
// many. The lanes are within the set's region, and the output has room for one
// more than Size().
std::size_t FindOptimizedCpuNearContacts(
        const OptimizedCpuNearTriangleSet &set,
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        const OptimizedCpuNearLanes &lanes,
        OptimizedCpuPacketTriangle *contacts) noexcept;

// For queries in this region of the world.
OptimizedCpuNearMargins OptimizedCpuNearMarginsFor(
        const GmIso4 &meshIso,
        const GmVec3 &minimum,
        const GmVec3 &maximum) noexcept;
// With its OptimizedCpuRotationSkew, which has to be small enough.
OptimizedCpuNearMargins OptimizedCpuNearMarginsOf(
        const GmIso4 &meshIso,
        float skew,
        const GmVec3 &minimum,
        const GmVec3 &maximum) noexcept;

// The boxes that the ordinary collision takes of a turned ellipsoid are larger
// than what the ellipsoid reaches: up to sqrt(3) times in the mesh's space, and
// 3 times against a record, where it turns the box of its box. So they reach
// farther out than the region by these shares of half its size.
constexpr float OptimizedCpuNearLooseness = 0.74f;
constexpr float OptimizedCpuNearRecordLooseness = 2.01f;

#endif
