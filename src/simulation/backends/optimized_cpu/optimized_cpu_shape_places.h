#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_SHAPE_PLACES_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_SHAPE_PLACES_H

// What a pass works out for a car that is not Stadium's eight ellipsoids, but
// any one to eight ellipsoids and spheres.

#include <cmath>
#include <cstddef>

#include "engine/core/gm_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet.h"

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

// The places of the eight lanes of a packet, whose radii are there already.
// The lanes are turned and nothing else, or the search does not take them.
inline void FillOptimizedCpuShapePacket(
        const GmIso4 *const (&places)[8u],
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared) noexcept {
    OptimizedCpuPacketFloatLanes *const rows[12u] = {
        &prepared->worldXx, &prepared->worldYx, &prepared->worldZx,
        &prepared->worldXy, &prepared->worldYy, &prepared->worldZy,
        &prepared->worldXz, &prepared->worldYz, &prepared->worldZz,
        &prepared->worldTx, &prepared->worldTy, &prepared->worldTz,
    };
    static_assert(sizeof(GmIso4) == 12u * sizeof(float));
#if defined(__SSE2__)
    for (std::size_t first = 0u; first < 8u; first += 4u) {
        for (std::size_t part = 0u; part < 12u; part += 4u) {
            const auto four = [&](std::size_t lane) {
                return _mm_loadu_ps(
                        reinterpret_cast<const float *>(places[first + lane]) +
                        part);
            };
            __m128 a = four(0u);
            __m128 b = four(1u);
            __m128 c = four(2u);
            __m128 d = four(3u);
            _MM_TRANSPOSE4_PS(a, b, c, d);
            _mm_store_ps(rows[part]->values.data() + first, a);
            _mm_store_ps(rows[part + 1u]->values.data() + first, b);
            _mm_store_ps(rows[part + 2u]->values.data() + first, c);
            _mm_store_ps(rows[part + 3u]->values.data() + first, d);
        }
    }
#else
    for (std::size_t lane = 0u; lane < 8u; ++lane) {
        const float *const place =
                reinterpret_cast<const float *>(places[lane]);
        for (std::size_t value = 0u; value < 12u; ++value) {
            rows[value]->values[lane] = place[value];
        }
    }
#endif
    prepared->FinishRadii();
}

// The square of how far a box around this place reaches from it at most. In
// single precision: the search takes one part in a hundred more.
inline float OptimizedCpuSquaredBoxReach(
        const GmBoxAligned &box, const GmVec3 &place) noexcept {
#if defined(__SSE2__)
    static_assert(sizeof(GmBoxAligned) == 6u * sizeof(float));
    const float *const values = reinterpret_cast<const float *>(&box);
    const __m128 noSign = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
    const __m128 last = _mm_loadu_ps(values + 2u);
    const __m128 size = _mm_shuffle_ps(last, last, _MM_SHUFFLE(3, 3, 2, 1));
    const __m128 reach = _mm_add_ps(
            _mm_and_ps(_mm_sub_ps(_mm_loadu_ps(values),
                                  _mm_setr_ps(place.x, place.y, place.z, 0.0f)),
                       noSign),
            size);
    const __m128 squares = _mm_mul_ps(reach, reach);
    return _mm_cvtss_f32(_mm_add_ss(
            _mm_add_ss(squares, _mm_shuffle_ps(squares, squares, 1)),
            _mm_movehl_ps(squares, squares)));
#else
    const float x = std::fabs(box.center.x - place.x) + box.halfExtents.x;
    const float y = std::fabs(box.center.y - place.y) + box.halfExtents.y;
    const float z = std::fabs(box.center.z - place.z) + box.halfExtents.z;
    return (x * x + y * y) + z * z;
#endif
}

#endif
