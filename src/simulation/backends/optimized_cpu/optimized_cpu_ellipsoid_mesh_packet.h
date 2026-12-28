#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_ELLIPSOID_MESH_PACKET_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_ELLIPSOID_MESH_PACKET_H

#include <array>
#include <cstddef>
#include <cstdint>

#include "engine/physics/collision/hms_collision.h"
#include "engine/physics/geometry/gm_surface.h"
#include "engine/physics/geometry/plug_surface.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_native_binary32_collision.h"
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
    // Archived TMNF Stadium meshes in the broad replay corpus peak at depth
    // 20. Deeper valid meshes remain exact through the scalar fallback because
    // the certified depth is rejected before any packet collision is emitted.
    static constexpr std::size_t TraversalCapacity = 24u;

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
    std::array<GmLocalMaterialIndex, Width> materials;
    std::array<CGmCollisionBuffer *, Width> buffers;
    std::size_t laneCount;
    std::uint32_t preparedMask;
};

struct OptimizedCpuCertifiedStaticMeshPacket {
    const GmSurfMesh *sourceMesh = nullptr;
    GmIso4 meshIso{};
    GmIso4 meshInverse{};
    const OptimizedCpuStaticMeshTriangleSidecar *triangles = nullptr;
    OptimizedCpuStaticMeshTriangleHierarchyView hierarchy{};

    bool IsAvailable(void) const noexcept {
        return sourceMesh != nullptr && triangles != nullptr &&
               hierarchy.cells != nullptr && hierarchy.depths != nullptr &&
               hierarchy.packetCells != nullptr &&
               hierarchy.count != 0u;
    }
};

// A triangle of a static surface, by its cell, and the lanes that may touch it.
struct OptimizedCpuPacketTriangle {
    u32 recordIndex = 0u;
    u32 cellIndex = 0u;
    std::uint32_t laneMask = 0u;
};

// Whose contacts the packet makes, to write each of them once.
struct OptimizedCpuPacketContactOwners {
    CHmsCorpus *movingCorpus = nullptr;
    const CHmsItem::SHmsCollisionGroupPair *groupPair = nullptr;
    CHmsCorpus *staticCorpus = nullptr;
    CPlugTree *staticTree = nullptr;
    const CPlugSurface *staticSurface = nullptr;
    // Those of the active lanes are set.
    std::array<SHmsSphereBufferContact *, 8u> buffers;
    std::array<CPlugTree *, 8u> trees;
    std::array<const CPlugSurface *, 8u> surfaces;
};

// The packet against these triangles only, in the order of their cells: what
// the whole mesh gives if no lane touches any other triangle.
bool GmCollision_PreparedEllipsoidPacket_Triangles_InlineMathOptimizedCpuNativeBinary32WithCertifiedStaticMesh(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *triangles,
        std::size_t triangleCount,
        const OptimizedCpuPacketContactOwners &owners,
        std::uint32_t *hitMask) noexcept;

// The same for a sphere, which is one of the lanes that the triangles name.
bool GmCollision_Sphere_Triangles_InlineMathOptimizedCpuNativeBinary32WithCertifiedStaticMesh(
        const GmIso4 &sphereIso,
        const GmSurfSphere &sphere,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *triangles,
        std::size_t triangleCount,
        std::uint32_t laneMask,
        CGmCollisionBuffer &collisionBuffer);

bool PrepareOptimizedCpuEllipsoidMeshPacket(
        const OptimizedCpuEllipsoidMeshPacketLane *lanes,
        std::size_t laneCount,
        std::uint32_t preparedMask,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared) noexcept;

bool GmCollision_PreparedEllipsoidPacket_Mesh_InlineMathOptimizedCpuNativeBinary32WithStaticCache(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::uint32_t activeMask,
        const LocatedGmSurf &mesh,
        const GmIso4 &meshInverse,
        const OptimizedCpuStaticMeshTriangleSidecar &triangles,
        std::uint32_t *hitMask) noexcept;

bool GmCollision_PreparedEllipsoidPacket_Mesh_InlineMathOptimizedCpuNativeBinary32WithCertifiedStaticMesh(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        std::uint32_t *hitMask) noexcept;

#endif
