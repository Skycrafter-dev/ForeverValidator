#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_ELLIPSOID_MESH_PACKET_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_ELLIPSOID_MESH_PACKET_H

#include <array>
#include <cstddef>
#include <cstdint>

#include "engine/physics/collision/hms_collision.h"
#include "engine/physics/geometry/gm_surface.h"
#include "engine/physics/geometry/plug_surface.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_branch_hints.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_native_binary32_collision.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_pass_contacts.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_mesh_triangle_sidecar.h"

struct alignas(32) OptimizedCpuPacketFloatLanes {
    // Prepared packets are always populated through the preparation routine.
    // Leave default-initialized destination storage untouched so callers do
    // not clear the full packet before that routine builds its authoritative
    // value-initialized candidate.
    std::array<float, 8u> values;
};

struct alignas(32) OptimizedCpuPreparedEllipsoidMeshPacket {
    static constexpr std::size_t Width = 8u;

    OptimizedCpuPacketFloatLanes worldXx;
    OptimizedCpuPacketFloatLanes worldXy;
    OptimizedCpuPacketFloatLanes worldXz;
    OptimizedCpuPacketFloatLanes worldYx;
    OptimizedCpuPacketFloatLanes worldYy;
    OptimizedCpuPacketFloatLanes worldYz;
    OptimizedCpuPacketFloatLanes worldZx;
    OptimizedCpuPacketFloatLanes worldZy;
    OptimizedCpuPacketFloatLanes worldZz;
    OptimizedCpuPacketFloatLanes worldTx;
    OptimizedCpuPacketFloatLanes worldTy;
    OptimizedCpuPacketFloatLanes worldTz;
    OptimizedCpuPacketFloatLanes radiiX;
    OptimizedCpuPacketFloatLanes radiiY;
    OptimizedCpuPacketFloatLanes radiiZ;
    OptimizedCpuPacketFloatLanes inverseRadiiX;
    OptimizedCpuPacketFloatLanes inverseRadiiY;
    OptimizedCpuPacketFloatLanes inverseRadiiZ;
    // The largest of the inverse radii.
    OptimizedCpuPacketFloatLanes largestInverse;
    // How far a rotation that is not quite one may move a point of the unit
    // sphere, if the search among the near triangles takes it.
    OptimizedCpuPacketFloatLanes turnRoom;

    void SetRadii(std::size_t lane, const GmVec3 &radii) noexcept;
    // SetRadii of all lanes at once, whose radii are in their places.
    void FinishRadii(void) noexcept;
    // Whether a lane is turned and nothing else, up to what the search among
    // the near triangles allows for. After SetRadii it is.
    void SetIsTurned(std::size_t lane, bool isTurned) noexcept;
};

// How a mesh is turned: most are only turned by whole quarters around the
// upright axis, which takes no products.
struct OptimizedCpuMeshTurn {
    enum class Kind : std::uint8_t {
        // Any other way, or at a place with a zero in it.
        Other,
        // The world's x and z are the mesh's, or their negatives.
        Straight,
        // The world's x is the mesh's z or its negative, its z the mesh's x.
        Across,
    };
    Kind kind = Kind::Other;
    // Sign bits of what the world's x and z are made of.
    u32 signX = 0u;
    u32 signZ = 0u;
};

OptimizedCpuMeshTurn OptimizedCpuMeshTurnOf(
        const GmIso4 &meshIso, const GmIso4 &meshInverse) noexcept;

struct OptimizedCpuCertifiedStaticMeshPacket {
    const GmSurfMesh *sourceMesh = nullptr;
    GmIso4 meshIso{};
    GmIso4 meshInverse{};
    const OptimizedCpuStaticMeshTriangleSidecar *triangles = nullptr;
    OptimizedCpuStaticMeshTriangleHierarchyView hierarchy{};
    OptimizedCpuMeshTurn turn{};

    bool IsAvailable(void) const noexcept {
        return sourceMesh != nullptr && triangles != nullptr &&
               hierarchy.cells != nullptr &&
               hierarchy.packetCells != nullptr &&
               hierarchy.count != 0u;
    }
};

// A triangle of a static surface, by its cell, and the lanes that may touch it.
struct alignas(16) OptimizedCpuPacketTriangle {
    u32 recordIndex = 0u;
    u32 cellIndex = 0u;
    std::uint32_t laneMask = 0u;
    u32 unused = 0u;
};

// The packet against these triangles only, in the order of their cells: what
// the whole mesh gives if no lane touches any other triangle. Adds to the
// contacts, and returns the lanes that have some.
FV_TICK_CALL
std::uint32_t GmCollision_PreparedEllipsoidPacket_Triangles_InlineMathOptimizedCpuNativeBinary32WithCertifiedStaticMesh(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *triangles,
        std::size_t triangleCount,
        const OptimizedCpuPacketContactOwners &owners,
        OptimizedCpuPassContacts *contacts) noexcept;

// A sphere with this center in the world against the triangle of a cell, whose
// box and those of all around it the sphere's has to meet besides. Fills the
// contact, all but the sphere's materials.
bool GmCollision_Sphere_Triangle_InlineMathOptimizedCpuNativeBinary32(
        const GmVec3 &center,
        const GmSurfSphere &sphere,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        u32 cellIndex,
        GmCollision *contact);

#endif
