#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <typeinfo>

#include "engine/physics/collision/gm_collision_buffer.h"
#include "engine/physics/geometry/gm_surface.h"
#include "engine/physics/geometry/physics_tolerances.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_mesh_triangle_sidecar.h"

#if (defined(__i386__) || defined(__x86_64__)) && \
        (defined(__GNUC__) || defined(__clang__))
#define FV_E031_HAS_X86_PACKET 1
#include <immintrin.h>
#if defined(_WIN32)
#include <intrin.h>
#endif
#else
#define FV_E031_HAS_X86_PACKET 0
#endif

namespace {

constexpr std::size_t PacketWidth =
        OptimizedCpuPreparedEllipsoidMeshPacket::Width;
constexpr std::size_t PacketTraversalCapacity =
        OptimizedCpuPreparedEllipsoidMeshPacket::TraversalCapacity;

bool IsFiniteTransform(const GmIso4 &transform) noexcept {
    const float values[] = {
        transform.rotation.basisX.x,
        transform.rotation.basisX.y,
        transform.rotation.basisX.z,
        transform.rotation.basisY.x,
        transform.rotation.basisY.y,
        transform.rotation.basisY.z,
        transform.rotation.basisZ.x,
        transform.rotation.basisZ.y,
        transform.rotation.basisZ.z,
        transform.translation.x,
        transform.translation.y,
        transform.translation.z,
    };
    for (float value : values) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

bool BuildPreparedPacket(
        const OptimizedCpuEllipsoidMeshPacketLane *lanes,
        std::size_t laneCount,
        std::uint32_t requestedMask,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared) noexcept {
    if (lanes == nullptr || prepared == nullptr || laneCount < 2u ||
        laneCount > PacketWidth) {
        return false;
    }
    const std::uint32_t laneMask =
            (1u << static_cast<unsigned int>(laneCount)) - 1u;
    requestedMask &= laneMask;
    OptimizedCpuPreparedEllipsoidMeshPacket candidate{};
    candidate.laneCount = laneCount;
    candidate.preparedMask = requestedMask;
    if (requestedMask == 0u) {
        *prepared = candidate;
        return true;
    }

    for (std::size_t lane = 0u; lane < laneCount; ++lane) {
        if ((requestedMask & (1u << lane)) == 0u) {
            continue;
        }
        const LocatedGmSurf *located = lanes[lane].ellipsoid;
        if (located == nullptr || located->surf == nullptr ||
            located->iso == nullptr ||
            lanes[lane].collisionBuffer == nullptr ||
            typeid(*located->surf) != typeid(GmSurfEllipsoid)) {
            return false;
        }
        const GmSurfEllipsoid &ellipsoid =
                static_cast<const GmSurfEllipsoid &>(*located->surf);
        const GmVec3 radii = ellipsoid.radii;
        if (!(0.0f < radii.x && 0.0f < radii.y && 0.0f < radii.z) ||
            !std::isfinite(radii.x) || !std::isfinite(radii.y) ||
            !std::isfinite(radii.z)) {
            return false;
        }
        const GmIso4 ellipsoidWorld = located->enabled == 0
                ? GmIso4{
                      {{1.0f, 0.0f, 0.0f},
                       {0.0f, 1.0f, 0.0f},
                       {0.0f, 0.0f, 1.0f}},
                      {0.0f, 0.0f, 0.0f}}
                : *located->iso;
        candidate.worldXx.values[lane] =
                ellipsoidWorld.rotation.basisX.x;
        candidate.worldXy.values[lane] =
                ellipsoidWorld.rotation.basisY.x;
        candidate.worldXz.values[lane] =
                ellipsoidWorld.rotation.basisZ.x;
        candidate.worldYx.values[lane] =
                ellipsoidWorld.rotation.basisX.y;
        candidate.worldYy.values[lane] =
                ellipsoidWorld.rotation.basisY.y;
        candidate.worldYz.values[lane] =
                ellipsoidWorld.rotation.basisZ.y;
        candidate.worldZx.values[lane] =
                ellipsoidWorld.rotation.basisX.z;
        candidate.worldZy.values[lane] =
                ellipsoidWorld.rotation.basisY.z;
        candidate.worldZz.values[lane] =
                ellipsoidWorld.rotation.basisZ.z;
        candidate.worldTx.values[lane] = ellipsoidWorld.translation.x;
        candidate.worldTy.values[lane] = ellipsoidWorld.translation.y;
        candidate.worldTz.values[lane] = ellipsoidWorld.translation.z;
        candidate.radiiX.values[lane] = radii.x;
        candidate.radiiY.values[lane] = radii.y;
        candidate.radiiZ.values[lane] = radii.z;
        candidate.inverseRadiiX.values[lane] = 1.0f / radii.x;
        candidate.inverseRadiiY.values[lane] = 1.0f / radii.y;
        candidate.inverseRadiiZ.values[lane] = 1.0f / radii.z;
        candidate.materials[lane] = ellipsoid.material;
        candidate.buffers[lane] = lanes[lane].collisionBuffer;
    }
    *prepared = candidate;
    return true;
}

#if FV_E031_HAS_X86_PACKET

#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd.h"

// Lanes of ellipsoids with a triangle each.
struct PacketPairs {
    // Eight of each; those after the count are valid, but no pairs.
    const std::uint8_t *lanes;
    const u32 *triangleIndices;
    std::size_t count;
    const OptimizedCpuStaticMeshTriangleSidecar *mesh;

    const OptimizedCpuStaticMeshTriangleData &Triangle(
            std::size_t pair) const noexcept {
        return mesh->TriangleAt(triangleIndices[pair]);
    }
};

// What the pairs of a packet touch: x, y and z.
struct alignas(32) PacketPairContacts {
    using Values = std::array<float, PacketWidth>;
    Values normal[3u];
    Values separation[3u];
    Values point[3u];
    Values extra[3u];
};

// Each contact is written once, with its materials and owners. Returns the
// lanes that have one.
__attribute__((noinline, flatten)) std::uint32_t WritePairContacts(
        const OptimizedCpuPreparedEllipsoidMeshPacket &setup,
        const OptimizedCpuPacketContactOwners &owners,
        const PacketPairs &pairs,
        const PacketPairContacts &contacts,
        std::uint32_t hitBits,
        std::uint32_t faceBits) noexcept {
    const auto vector = [](const PacketPairContacts::Values (&values)[3u],
                           std::size_t pair) {
        return GmVec3{
                values[0u][pair], values[1u][pair], values[2u][pair]};
    };
    std::uint32_t hitLanes = 0u;
    for (std::uint32_t left = hitBits; left != 0u; left &= left - 1u) {
        const std::size_t pair =
                static_cast<std::size_t>(__builtin_ctz(left));
        const u32 lane = pairs.lanes[pair];
        const GmLocalMaterialIndex movingMaterial = setup.materials[lane];
        const GmLocalMaterialIndex staticMaterial =
                pairs.Triangle(pair).material;
        owners.buffers[lane]->AddPhysicalCollision(
                GmCollision{
                    vector(contacts.separation, pair),
                    vector(contacts.normal, pair),
                    vector(contacts.point, pair),
                    movingMaterial,
                    staticMaterial,
                    owners.surfaces[lane]->SurfaceMaterialIdFromLocalIndex(
                            movingMaterial),
                    owners.staticSurface->SurfaceMaterialIdFromLocalIndex(
                            staticMaterial),
                    (faceBits & (1u << pair)) != 0u,
                    vector(contacts.extra, pair),
                },
                owners.movingCorpus,
                owners.trees[lane],
                owners.staticCorpus,
                owners.staticTree,
                owners.groupPair);
        hitLanes |= 1u << lane;
    }
    return hitLanes;
}

// The packet once per instruction set (the processor picks one:
// OptimizedCpuPacketIsaInUse).
namespace packet_avx2 {
#define FV_PACKET_TARGET __attribute__((target("avx2")))
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx2")))
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_TARGET
#undef FV_PACKET_INLINE
}  // namespace packet_avx2

namespace packet_avx512 {
#define FV_PACKET_TARGET __attribute__((target("avx2,avx512vl,avx512dq")))
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx2,avx512vl,avx512dq")))
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_TARGET
#undef FV_PACKET_INLINE
}  // namespace packet_avx512

namespace packet_avx {
#define FV_PACKET_TARGET __attribute__((target("avx")))
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx")))
#define FV_PACKET_AVX_INTEGERS
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_AVX_INTEGERS
#undef FV_PACKET_TARGET
#undef FV_PACKET_INLINE
}  // namespace packet_avx

namespace packet_sse2 {
#define FV_PACKET_TARGET __attribute__((target("sse2")))
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("sse2")))
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_sse2.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_TARGET
#undef FV_PACKET_INLINE
}  // namespace packet_sse2

// The packet on the instruction set in use (a set the processor has).
bool RunPacket(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::uint32_t activeMask,
        const GmIso4 &meshIso,
        const GmIso4 &meshInverse,
        const OptimizedCpuStaticMeshTriangleSidecar &triangles,
        const OptimizedCpuStaticMeshTriangleHierarchyView &hierarchy,
        std::uint32_t *hitMask) noexcept {
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx512:
        return packet_avx512::RunPacket(prepared, activeMask, meshIso, meshInverse, triangles, hierarchy, hitMask);
    case OptimizedCpuPacketIsa::Avx2:
        return packet_avx2::RunPacket(prepared, activeMask, meshIso, meshInverse, triangles, hierarchy, hitMask);
    case OptimizedCpuPacketIsa::Avx:
        return packet_avx::RunPacket(prepared, activeMask, meshIso, meshInverse, triangles, hierarchy, hitMask);
    case OptimizedCpuPacketIsa::Sse2:
        return packet_sse2::RunPacket(prepared, activeMask, meshIso, meshInverse, triangles, hierarchy, hitMask);
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    return false;
}

bool RunPacketTriangles(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *triangles,
        std::size_t triangleCount,
        const OptimizedCpuPacketContactOwners &owners,
        std::uint32_t *hitMask) noexcept {
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx512:
        return packet_avx512::RunPacketTriangles(prepared, activeMask, mesh, triangles, triangleCount, owners, hitMask);
    case OptimizedCpuPacketIsa::Avx2:
        return packet_avx2::RunPacketTriangles(prepared, activeMask, mesh, triangles, triangleCount, owners, hitMask);
    case OptimizedCpuPacketIsa::Avx:
        return packet_avx::RunPacketTriangles(prepared, activeMask, mesh, triangles, triangleCount, owners, hitMask);
    case OptimizedCpuPacketIsa::Sse2:
        return packet_sse2::RunPacketTriangles(prepared, activeMask, mesh, triangles, triangleCount, owners, hitMask);
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    return false;
}

#endif

#if FV_E031_HAS_X86_PACKET && defined(_WIN32)
// The registers that the system saves. GCC allows the instruction only in a
// function made for it.
#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
unsigned long long EnabledProcessorStates(void) noexcept {
    return _xgetbv(0);
}
#endif

}  // namespace

// The best instruction set the processor and the system have (AVX and AVX-512
// need the system to save their registers), lowered by FOREVERVALIDATOR_CPU.
OptimizedCpuPacketIsa OptimizedCpuPacketIsaInUse(void) noexcept {
#if FV_E031_HAS_X86_PACKET
    static const OptimizedCpuPacketIsa isa = []() noexcept {
        OptimizedCpuPacketIsa best = OptimizedCpuPacketIsa::Sse2;
#if defined(_WIN32)
        int registers[4]{};
        __cpuidex(registers, 0, 0);
        const int highest = registers[0];
        __cpuidex(registers, 1, 0);
        constexpr int OsXsave = 1 << 27;
        constexpr int Avx = 1 << 28;
        constexpr unsigned long long XmmAndYmmState = 0x6ull;
        constexpr unsigned long long Avx512State = 0xe6ull;
        if ((registers[2] & (OsXsave | Avx)) == (OsXsave | Avx) &&
            (EnabledProcessorStates() & XmmAndYmmState) == XmmAndYmmState) {
            best = OptimizedCpuPacketIsa::Avx;
            if (highest >= 7) {
                __cpuidex(registers, 7, 0);
                constexpr unsigned int Avx2 = 1u << 5;
                constexpr unsigned int Avx512 =
                        (1u << 16) | (1u << 17) | (1u << 31);  // F, DQ, VL
                const unsigned int features =
                        static_cast<unsigned int>(registers[1]);
                if ((features & Avx2) != 0u) {
                    best = (features & Avx512) == Avx512 &&
                                   (EnabledProcessorStates() & Avx512State) ==
                                           Avx512State
                            ? OptimizedCpuPacketIsa::Avx512
                            : OptimizedCpuPacketIsa::Avx2;
                }
            }
        }
#else
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx2") != 0) {
            best = __builtin_cpu_supports("avx512vl") != 0 &&
                           __builtin_cpu_supports("avx512dq") != 0
                    ? OptimizedCpuPacketIsa::Avx512
                    : OptimizedCpuPacketIsa::Avx2;
        } else if (__builtin_cpu_supports("avx") != 0) {
            best = OptimizedCpuPacketIsa::Avx;
        }
#endif
        const char *const asked = std::getenv("FOREVERVALIDATOR_CPU");
        if (asked != nullptr) {
            const OptimizedCpuPacketIsa limit =
                    std::strcmp(asked, "scalar") == 0 ? OptimizedCpuPacketIsa::Scalar
                    : std::strcmp(asked, "sse2") == 0 ? OptimizedCpuPacketIsa::Sse2
                    : std::strcmp(asked, "avx") == 0  ? OptimizedCpuPacketIsa::Avx
                    : std::strcmp(asked, "avx2") == 0 ? OptimizedCpuPacketIsa::Avx2
                                                      : OptimizedCpuPacketIsa::Avx512;
            if (limit < best) best = limit;
        }
        return best;
    }();
    return isa;
#else
    return OptimizedCpuPacketIsa::Scalar;
#endif
}

bool OptimizedCpuEllipsoidMeshPacketAvailable(void) noexcept {
    return OptimizedCpuPacketIsaInUse() != OptimizedCpuPacketIsa::Scalar;
}

bool PrepareOptimizedCpuEllipsoidMeshPacket(
        const OptimizedCpuEllipsoidMeshPacketLane *lanes,
        std::size_t laneCount,
        std::uint32_t preparedMask,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared) noexcept {
    if (!OptimizedCpuEllipsoidMeshPacketAvailable()) {
        return false;
    }
    return BuildPreparedPacket(
            lanes, laneCount, preparedMask, prepared);
}

bool GmCollision_PreparedEllipsoidPacket_Mesh_InlineMathOptimizedCpuNativeBinary32WithStaticCache(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::uint32_t activeMask,
        const LocatedGmSurf &mesh,
        const GmIso4 &meshInverse,
        const OptimizedCpuStaticMeshTriangleSidecar &triangles,
        std::uint32_t *hitMask) noexcept {
    if (hitMask == nullptr || prepared.laneCount < 2u ||
        prepared.laneCount > PacketWidth) {
        return false;
    }
    *hitMask = 0u;
    const std::uint32_t laneMask =
            (1u << static_cast<unsigned int>(prepared.laneCount)) - 1u;
    activeMask &= laneMask;
    if ((activeMask & ~prepared.preparedMask) != 0u ||
        mesh.surf == nullptr || mesh.iso == nullptr ||
        typeid(*mesh.surf) != typeid(GmSurfMesh) ||
        !IsFiniteTransform(meshInverse) ||
        !triangles.IsFor(static_cast<const GmSurfMesh &>(*mesh.surf))) {
        return false;
    }
    if (activeMask == 0u) {
        return true;
    }
#if FV_E031_HAS_X86_PACKET
    OptimizedCpuStaticMeshTriangleHierarchyView hierarchy;
    if (!triangles.TriangleHierarchyView(&hierarchy)) {
        return false;
    }
    return RunPacket(
            prepared,
            activeMask,
            *mesh.iso,
            meshInverse,
            triangles,
            hierarchy,
            hitMask);
#else
    return false;
#endif
}

bool GmCollision_PreparedEllipsoidPacket_Mesh_InlineMathOptimizedCpuNativeBinary32WithCertifiedStaticMesh(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        std::uint32_t *hitMask) noexcept {
    if (hitMask == nullptr || prepared.laneCount < 2u ||
        prepared.laneCount > PacketWidth) {
        return false;
    }
    *hitMask = 0u;
    const std::uint32_t laneMask =
            (1u << static_cast<unsigned int>(prepared.laneCount)) - 1u;
    activeMask &= laneMask;
    if ((activeMask & ~prepared.preparedMask) != 0u ||
        !mesh.IsAvailable()) {
        return false;
    }
    if (activeMask == 0u) {
        return true;
    }
#if FV_E031_HAS_X86_PACKET
    return RunPacket(
            prepared,
            activeMask,
            mesh.meshIso,
            mesh.meshInverse,
            *mesh.triangles,
            mesh.hierarchy,
            hitMask);
#else
    return false;
#endif
}

bool GmCollision_PreparedEllipsoidPacket_Triangles_InlineMathOptimizedCpuNativeBinary32WithCertifiedStaticMesh(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *triangles,
        std::size_t triangleCount,
        const OptimizedCpuPacketContactOwners &owners,
        std::uint32_t *hitMask) noexcept {
    *hitMask = 0u;
#if FV_E031_HAS_X86_PACKET
    return RunPacketTriangles(
            prepared, activeMask, mesh, triangles, triangleCount, owners, hitMask);
#else
    (void)prepared;
    (void)activeMask;
    (void)mesh;
    (void)triangles;
    (void)triangleCount;
    (void)owners;
    return false;
#endif
}

bool GmCollision_EllipsoidPacket_Mesh_InlineMathOptimizedCpuNativeBinary32WithStaticCache(
        const OptimizedCpuEllipsoidMeshPacketLane *lanes,
        std::size_t laneCount,
        std::uint32_t activeMask,
        const LocatedGmSurf &mesh,
        const GmIso4 &meshInverse,
        const OptimizedCpuStaticMeshTriangleSidecar &triangles,
        std::uint32_t *hitMask) noexcept {
    if (hitMask == nullptr || !OptimizedCpuEllipsoidMeshPacketAvailable()) {
        return false;
    }
    *hitMask = 0u;
    if (mesh.surf == nullptr || typeid(*mesh.surf) != typeid(GmSurfMesh) ||
        !triangles.IsFor(static_cast<const GmSurfMesh &>(*mesh.surf))) {
        return false;
    }
    if (mesh.iso == nullptr || !IsFiniteTransform(meshInverse)) {
        return false;
    }
    OptimizedCpuPreparedEllipsoidMeshPacket prepared;
    if (!BuildPreparedPacket(
                lanes, laneCount, activeMask, &prepared)) {
        return false;
    }
    return GmCollision_PreparedEllipsoidPacket_Mesh_InlineMathOptimizedCpuNativeBinary32WithStaticCache(
            prepared,
            activeMask,
            mesh,
            meshInverse,
            triangles,
            hitMask);
}

#undef FV_E031_HAS_X86_PACKET
