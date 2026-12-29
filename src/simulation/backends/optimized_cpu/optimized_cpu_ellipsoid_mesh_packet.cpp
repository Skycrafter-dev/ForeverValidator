#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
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

#if FV_E031_HAS_X86_PACKET

#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd.h"

// Lanes of ellipsoids with a triangle each.
struct PacketPairs {
    // Eight of each; those after the last pair are valid, but no pairs. The
    // lanes are bytes.
    std::uint64_t lanes;
    const u32 *cells;
    const OptimizedCpuStaticMeshPacketTriangle *triangles;

    u32 Lane(std::size_t pair) const noexcept {
        return static_cast<u32>(lanes >> (pair * 8u)) & 0xffu;
    }

    const float *Values(std::size_t pair) const noexcept {
        return reinterpret_cast<const float *>(&triangles[cells[pair]]);
    }
};

// AVX-512 comes with FMA, but nothing here may be fused. The build sees to that
// with -ffp-contract=off; this only covers a call without it, not one with
// -ffp-contract=fast.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

// The packet once per instruction set (the processor picks one:
// OptimizedCpuPacketIsaInUse).
namespace packet_avx2 {
#define FV_PACKET_TARGET FV_TICK_CALL __attribute__((target("avx2,bmi,bmi2,popcnt")))
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx2,bmi,bmi2,popcnt")))
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_TARGET
#undef FV_PACKET_INLINE
}  // namespace packet_avx2

namespace packet_avx512 {
#define FV_PACKET_TARGET FV_TICK_CALL __attribute__((target("avx2,bmi,bmi2,popcnt,avx512vl,avx512dq")))
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("avx2,bmi,bmi2,popcnt,avx512vl,avx512dq")))
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_avx.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_TARGET
#undef FV_PACKET_INLINE
}  // namespace packet_avx512

namespace packet_avx {
#define FV_PACKET_TARGET FV_TICK_CALL __attribute__((target("avx")))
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
#define FV_PACKET_TARGET FV_TICK_CALL __attribute__((target("sse2")))
#define FV_PACKET_INLINE inline __attribute__((always_inline, target("sse2")))
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_sse2.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet_kernel.inc"
#include "simulation/backends/optimized_cpu/optimized_cpu_packet_simd_undef.inc"
#undef FV_PACKET_TARGET
#undef FV_PACKET_INLINE
}  // namespace packet_sse2

// 0 without a packet.
std::uint32_t RunPacketTriangles(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *triangles,
        std::size_t triangleCount,
        const OptimizedCpuPacketContactOwners &owners,
        OptimizedCpuPassContacts *contacts) noexcept {
    switch (OptimizedCpuPacketIsaInUse()) {
    case OptimizedCpuPacketIsa::Avx512:
        return packet_avx512::RunPacketTriangles(prepared, activeMask, mesh, triangles, triangleCount, owners, contacts);
    case OptimizedCpuPacketIsa::Avx2:
        return packet_avx2::RunPacketTriangles(prepared, activeMask, mesh, triangles, triangleCount, owners, contacts);
    case OptimizedCpuPacketIsa::Avx:
        return packet_avx::RunPacketTriangles(prepared, activeMask, mesh, triangles, triangleCount, owners, contacts);
    case OptimizedCpuPacketIsa::Sse2:
        return packet_sse2::RunPacketTriangles(prepared, activeMask, mesh, triangles, triangleCount, owners, contacts);
    case OptimizedCpuPacketIsa::Scalar:
        break;
    }
    return 0u;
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

// The best instruction set the processor and the system have (AVX and AVX-512
// need the system to save their registers), lowered by FOREVERVALIDATOR_CPU.
// AVX2 and AVX-512 are taken with FMA, BMI, BMI2 and POPCNT only, which every
// processor with AVX2 has; one that hides them gets the code for AVX.
OptimizedCpuPacketIsa FindPacketIsa(void) noexcept {
#if FV_E031_HAS_X86_PACKET
    OptimizedCpuPacketIsa best = OptimizedCpuPacketIsa::Sse2;
#if defined(_WIN32)
    int registers[4]{};
    __cpuidex(registers, 0, 0);
    const int highest = registers[0];
    __cpuidex(registers, 1, 0);
    constexpr int WithAvx2 = (1 << 12) | (1 << 23);  // FMA, POPCNT
    const bool hasThem = (registers[2] & WithAvx2) == WithAvx2;
    constexpr int OsXsave = 1 << 27;
    constexpr int Avx = 1 << 28;
    constexpr unsigned long long XmmAndYmmState = 0x6ull;
    constexpr unsigned long long Avx512State = 0xe6ull;
    if ((registers[2] & (OsXsave | Avx)) == (OsXsave | Avx) &&
        (EnabledProcessorStates() & XmmAndYmmState) == XmmAndYmmState) {
        best = OptimizedCpuPacketIsa::Avx;
        if (highest >= 7) {
            __cpuidex(registers, 7, 0);
            constexpr unsigned int Avx2 =
                    (1u << 3) | (1u << 5) | (1u << 8);  // BMI, AVX2, BMI2
            constexpr unsigned int Avx512 =
                    (1u << 16) | (1u << 17) | (1u << 31);  // F, DQ, VL
            const unsigned int features =
                    static_cast<unsigned int>(registers[1]);
            if (hasThem && (features & Avx2) == Avx2) {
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
    if (__builtin_cpu_supports("avx2") != 0 &&
        __builtin_cpu_supports("fma") != 0 &&
        __builtin_cpu_supports("bmi") != 0 &&
        __builtin_cpu_supports("bmi2") != 0 &&
        __builtin_cpu_supports("popcnt") != 0) {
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
#else
    return OptimizedCpuPacketIsa::Scalar;
#endif
}

}  // namespace

extern const OptimizedCpuPacketIsa OptimizedCpuPacketIsaFound = FindPacketIsa();

OptimizedCpuMeshTurn OptimizedCpuMeshTurnOf(
        const GmIso4 &meshIso, const GmIso4 &meshInverse) noexcept {
    OptimizedCpuMeshTurn turn;
    const GmMat3 &to = meshIso.rotation;
    const GmMat3 &from = meshInverse.rotation;
    const auto isOne = [](float value) { return std::fabs(value) == 1.0f; };
    const auto isPlace = [](const GmVec3 &value) {
        return value.x != 0.0f && value.y != 0.0f && value.z != 0.0f;
    };
    if (!isPlace(meshIso.translation) || !isPlace(meshInverse.translation) ||
        to.basisY.y != 1.0f || from.basisY.y != 1.0f ||
        to.basisY.x != 0.0f || to.basisY.z != 0.0f ||
        to.basisX.y != 0.0f || to.basisZ.y != 0.0f ||
        from.basisY.x != 0.0f || from.basisY.z != 0.0f ||
        from.basisX.y != 0.0f || from.basisZ.y != 0.0f ||
        to.basisX.x != from.basisX.x || to.basisZ.z != from.basisZ.z ||
        to.basisX.z != from.basisZ.x || to.basisZ.x != from.basisX.z) {
        return turn;
    }
    constexpr u32 Negative = 0x80000000u;
    const auto signOf = [](float value) {
        return value < 0.0f ? Negative : 0u;
    };
    if (isOne(to.basisX.x) && isOne(to.basisZ.z) &&
        to.basisX.z == 0.0f && to.basisZ.x == 0.0f) {
        turn.kind = OptimizedCpuMeshTurn::Kind::Straight;
        turn.signX = signOf(to.basisX.x);
        turn.signZ = signOf(to.basisZ.z);
    } else if (isOne(to.basisX.z) && isOne(to.basisZ.x) &&
               to.basisX.x == 0.0f && to.basisZ.z == 0.0f) {
        turn.kind = OptimizedCpuMeshTurn::Kind::Across;
        turn.signX = signOf(to.basisZ.x);
        turn.signZ = signOf(to.basisX.z);
    }
    return turn;
}

void OptimizedCpuPreparedEllipsoidMeshPacket::SetRadii(
        std::size_t lane, const GmVec3 &radii) noexcept {
    radiiX.values[lane] = radii.x;
    radiiY.values[lane] = radii.y;
    radiiZ.values[lane] = radii.z;
    inverseRadiiX.values[lane] = 1.0f / radii.x;
    inverseRadiiY.values[lane] = 1.0f / radii.y;
    inverseRadiiZ.values[lane] = 1.0f / radii.z;
    largestInverse.values[lane] = std::max(
            {inverseRadiiX.values[lane], inverseRadiiY.values[lane],
             inverseRadiiZ.values[lane]});
    SetIsTurned(lane, true);
}

// Three times what the lane's and the mesh's rotations may be off by, each of
// them (OptimizedCpuNearRotationTolerance), and some more.
constexpr float OptimizedCpuPacketTurnSkew = 8.0e-5f;

void OptimizedCpuPreparedEllipsoidMeshPacket::FinishRadii(void) noexcept {
#if defined(__SSE2__)
    for (std::size_t first = 0u; first < Width; first += 4u) {
        const __m128 x = _mm_load_ps(radiiX.values.data() + first);
        const __m128 y = _mm_load_ps(radiiY.values.data() + first);
        const __m128 z = _mm_load_ps(radiiZ.values.data() + first);
        const __m128 one = _mm_set1_ps(1.0f);
        const __m128 inverseX = _mm_div_ps(one, x);
        const __m128 inverseY = _mm_div_ps(one, y);
        const __m128 inverseZ = _mm_div_ps(one, z);
        const __m128 largest =
                _mm_max_ps(_mm_max_ps(inverseX, inverseY), inverseZ);
        _mm_store_ps(inverseRadiiX.values.data() + first, inverseX);
        _mm_store_ps(inverseRadiiY.values.data() + first, inverseY);
        _mm_store_ps(inverseRadiiZ.values.data() + first, inverseZ);
        _mm_store_ps(largestInverse.values.data() + first, largest);
        _mm_store_ps(turnRoom.values.data() + first,
                     _mm_mul_ps(_mm_mul_ps(_mm_max_ps(_mm_max_ps(x, y), z),
                                           largest),
                                _mm_set1_ps(OptimizedCpuPacketTurnSkew)));
    }
#else
    for (std::size_t lane = 0u; lane < Width; ++lane) {
        SetRadii(lane, {radiiX.values[lane], radiiY.values[lane],
                        radiiZ.values[lane]});
    }
#endif
}

void OptimizedCpuPreparedEllipsoidMeshPacket::SetIsTurned(
        std::size_t lane, bool isTurned) noexcept {
    turnRoom.values[lane] = isTurned
            ? std::max({radiiX.values[lane], radiiY.values[lane],
                        radiiZ.values[lane]}) *
                      largestInverse.values[lane] * OptimizedCpuPacketTurnSkew
            : std::numeric_limits<float>::infinity();
}

std::uint32_t GmCollision_PreparedEllipsoidPacket_Triangles_InlineMathOptimizedCpuNativeBinary32WithCertifiedStaticMesh(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *triangles,
        std::size_t triangleCount,
        const OptimizedCpuPacketContactOwners &owners,
        OptimizedCpuPassContacts *contacts) noexcept {
#if FV_E031_HAS_X86_PACKET
    return RunPacketTriangles(
            prepared, activeMask, mesh, triangles, triangleCount, owners,
            contacts);
#else
    (void)prepared;
    (void)activeMask;
    (void)mesh;
    (void)triangles;
    (void)triangleCount;
    (void)owners;
    (void)contacts;
    return 0u;
#endif
}

#undef FV_E031_HAS_X86_PACKET
