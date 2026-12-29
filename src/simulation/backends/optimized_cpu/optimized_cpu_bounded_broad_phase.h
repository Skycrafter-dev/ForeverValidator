#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_BOUNDED_BROAD_PHASE_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_BOUNDED_BROAD_PHASE_H

#include <cstdint>
#include <cstring>

#include "engine/core/gm_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vector3.h"

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

// Values whose products and sums in the tests of boxes neither overflow nor
// lose bits below the smallest numbers.
inline bool OptimizedCpuIsBoundedBroadPhaseFloat(float value) noexcept {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude == 0u) {
        return true;
    }
    const std::uint32_t exponent = magnitude >> 23u;
    return exponent >= 67u && exponent <= 187u;
}

inline bool OptimizedCpuIsBoundedBroadPhaseVector(const GmVec3 &value) noexcept {
    return OptimizedCpuIsBoundedBroadPhaseFloat(value.x) &&
           OptimizedCpuIsBoundedBroadPhaseFloat(value.y) &&
           OptimizedCpuIsBoundedBroadPhaseFloat(value.z);
}

inline bool OptimizedCpuIsBoundedBroadPhaseIso(const GmIso4 &value) noexcept {
#if defined(__SSE2__)
    // The same of all twelve; magnitudes compare as integers.
    static_assert(sizeof(GmIso4) == 12u * sizeof(float));
    const __m128i *const floats = reinterpret_cast<const __m128i *>(&value);
    const __m128i zero = _mm_setzero_si128();
    __m128i outside = zero;
    for (std::size_t index = 0u; index < 3u; ++index) {
        const __m128i magnitude = _mm_and_si128(
                _mm_loadu_si128(floats + index), _mm_set1_epi32(0x7fffffff));
        const __m128i tooSmall = _mm_andnot_si128(
                _mm_cmpeq_epi32(magnitude, zero),
                _mm_cmpgt_epi32(_mm_set1_epi32(67 << 23), magnitude));
        const __m128i tooLarge = _mm_cmpgt_epi32(
                magnitude, _mm_set1_epi32((188 << 23) - 1));
        outside = _mm_or_si128(outside, _mm_or_si128(tooSmall, tooLarge));
    }
    return _mm_movemask_epi8(outside) == 0;
#else
    return OptimizedCpuIsBoundedBroadPhaseVector(value.rotation.basisX) &&
           OptimizedCpuIsBoundedBroadPhaseVector(value.rotation.basisY) &&
           OptimizedCpuIsBoundedBroadPhaseVector(value.rotation.basisZ) &&
           OptimizedCpuIsBoundedBroadPhaseVector(value.translation);
#endif
}

// The same of a rotation and a translation.
inline bool OptimizedCpuIsBoundedBroadPhasePlace(
        const forevervalidator::simulation::OptimizedCpuColumns3 &rotation,
        const forevervalidator::simulation::OptimizedCpuVector3
                &translation) noexcept {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    // Mostly nothing is zero. Twice the bits have no sign, and what is below the
    // smallest wraps around to the largest numbers; compared as signed ones.
    const auto isFarOff = [](__m128 values) noexcept {
        const __m128i bits = _mm_castps_si128(values);
        return _mm_cmpgt_epi32(
                _mm_add_epi32(_mm_add_epi32(bits, bits),
                              _mm_set1_epi32(0x3d000000)),
                _mm_set1_epi32(-0x07000001));
    };
    static_assert(0x80000000u - (67u << 24u) == 0x3d000000u &&
                  ((188u - 67u) << 24u) - 1u - 0x80000000u ==
                          static_cast<std::uint32_t>(-0x07000001));
    const __m128i farOff = _mm_or_si128(
            _mm_or_si128(isFarOff(rotation.x.lanes),
                         isFarOff(rotation.y.lanes)),
            _mm_or_si128(isFarOff(rotation.z.lanes),
                         isFarOff(translation.lanes)));
    if ((_mm_movemask_ps(_mm_castsi128_ps(farOff)) & 7) == 0) {
        return true;
    }
    const auto isOutside = [](__m128 values) noexcept {
        const __m128i zero = _mm_setzero_si128();
        const __m128i magnitude = _mm_and_si128(
                _mm_castps_si128(values), _mm_set1_epi32(0x7fffffff));
        // Below the smallest without being zero, or above the largest.
        return _mm_or_si128(
                _mm_andnot_si128(
                        _mm_cmpeq_epi32(magnitude, zero),
                        _mm_cmpgt_epi32(_mm_set1_epi32(67 << 23), magnitude)),
                _mm_cmpgt_epi32(magnitude, _mm_set1_epi32((188 << 23) - 1)));
    };
    const __m128i outside = _mm_or_si128(
            _mm_or_si128(isOutside(rotation.x.lanes),
                         isOutside(rotation.y.lanes)),
            _mm_or_si128(isOutside(rotation.z.lanes),
                         isOutside(translation.lanes)));
    return (_mm_movemask_ps(_mm_castsi128_ps(outside)) & 7) == 0;
#else
    GmIso4 iso;
    rotation.x.Store(iso.rotation.basisX);
    rotation.y.Store(iso.rotation.basisY);
    rotation.z.Store(iso.rotation.basisZ);
    translation.Store(iso.translation);
    return OptimizedCpuIsBoundedBroadPhaseIso(iso);
#endif
}

#endif
