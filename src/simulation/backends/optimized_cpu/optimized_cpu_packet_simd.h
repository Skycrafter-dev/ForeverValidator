#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_PACKET_SIMD_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_PACKET_SIMD_H

// What the eight-lane collision packets need beyond AVX2's own instructions
// (optimized_cpu_packet_simd_avx.inc, optimized_cpu_packet_simd_sse2.inc):
// AVX2's integer operations on AVX, as two 128-bit halves, and every packet
// operation on SSE2, as two registers of four lanes. Each gives what the
// AVX2 instruction gives, bit for bit: the packets' results do not depend on
// the processor.
//
// x86 with GCC or Clang (clang-cl too) only.

#include <immintrin.h>

#include <cstdint>

#define FV_PACKET_AVX_INLINE inline __attribute__((always_inline, target("avx")))
#define FV_PACKET_SSE2_INLINE inline __attribute__((always_inline, target("sse2")))

// The lanes of each mask in order and how many they are. Whoever takes eight
// lanes at once and goes on by the count needs no loop over the mask's bits,
// whose end is hard to foresee.
struct OptimizedCpuPacketMaskLanes {
    std::uint8_t lanes[256u][8u];
    // The bit of each of them.
    std::uint8_t bits[256u][8u];
    std::uint8_t counts[256u];
};

constexpr OptimizedCpuPacketMaskLanes MakeOptimizedCpuPacketMaskLanes(void) {
    OptimizedCpuPacketMaskLanes table{};
    for (unsigned int mask = 0u; mask < 256u; ++mask) {
        for (std::uint8_t lane = 0u; lane < 8u; ++lane) {
            if ((mask & (1u << lane)) != 0u) {
                table.bits[mask][table.counts[mask]] =
                        static_cast<std::uint8_t>(1u << lane);
                table.lanes[mask][table.counts[mask]++] = lane;
            }
        }
    }
    return table;
}

inline constexpr OptimizedCpuPacketMaskLanes OptimizedCpuPacketLanesOf =
        MakeOptimizedCpuPacketMaskLanes();

namespace fv_packet_avx_integers {

FV_PACKET_AVX_INLINE __m256i join(__m128i low, __m128i high) {
    return _mm256_insertf128_si256(_mm256_castsi128_si256(low), high, 1);
}

FV_PACKET_AVX_INLINE __m128i low_half(__m256i value) {
    return _mm256_castsi256_si128(value);
}

FV_PACKET_AVX_INLINE __m128i high_half(__m256i value) {
    return _mm256_extractf128_si256(value, 1);
}

// The bitwise operations as AVX's float ones (the same bits).
FV_PACKET_AVX_INLINE __m256i and_si256(__m256i left, __m256i right) {
    return _mm256_castps_si256(
            _mm256_and_ps(_mm256_castsi256_ps(left), _mm256_castsi256_ps(right)));
}

FV_PACKET_AVX_INLINE __m256i andnot_si256(__m256i left, __m256i right) {
    return _mm256_castps_si256(
            _mm256_andnot_ps(_mm256_castsi256_ps(left), _mm256_castsi256_ps(right)));
}

FV_PACKET_AVX_INLINE __m256i or_si256(__m256i left, __m256i right) {
    return _mm256_castps_si256(
            _mm256_or_ps(_mm256_castsi256_ps(left), _mm256_castsi256_ps(right)));
}

FV_PACKET_AVX_INLINE __m256i cmpeq_epi32(__m256i left, __m256i right) {
    return join(_mm_cmpeq_epi32(low_half(left), low_half(right)),
                _mm_cmpeq_epi32(high_half(left), high_half(right)));
}

FV_PACKET_AVX_INLINE __m256i cmpgt_epi32(__m256i left, __m256i right) {
    return join(_mm_cmpgt_epi32(low_half(left), low_half(right)),
                _mm_cmpgt_epi32(high_half(left), high_half(right)));
}

FV_PACKET_AVX_INLINE __m256i subs_epi16(__m256i left, __m256i right) {
    return join(_mm_subs_epi16(low_half(left), low_half(right)),
                _mm_subs_epi16(high_half(left), high_half(right)));
}

template <int Count>
FV_PACKET_AVX_INLINE __m256i slli_epi32(__m256i value) {
    return join(_mm_slli_epi32(low_half(value), Count),
                _mm_slli_epi32(high_half(value), Count));
}

template <int Count>
FV_PACKET_AVX_INLINE __m256i srli_epi32(__m256i value) {
    return join(_mm_srli_epi32(low_half(value), Count),
                _mm_srli_epi32(high_half(value), Count));
}

template <int Count>
FV_PACKET_AVX_INLINE __m256i srai_epi32(__m256i value) {
    return join(_mm_srai_epi32(low_half(value), Count),
                _mm_srai_epi32(high_half(value), Count));
}

FV_PACKET_AVX_INLINE int movemask_epi8(__m256i value) {
    return static_cast<int>(static_cast<std::uint32_t>(_mm_movemask_epi8(low_half(value))) |
                            (static_cast<std::uint32_t>(_mm_movemask_epi8(high_half(value))) << 16u));
}

// Eight bytes as integers.
FV_PACKET_AVX_INLINE __m256i lanes_epi32(const std::uint64_t &bytes) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i words = _mm_unpacklo_epi8(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(&bytes)), zero);
    return join(_mm_unpacklo_epi16(words, zero),
                _mm_unpackhi_epi16(words, zero));
}

// AVX2's vpermps: the values of these lanes.
FV_PACKET_AVX_INLINE __m256 pick_ps(__m256 values, __m256i lanes) {
    const __m256 low = _mm256_permutevar_ps(
            _mm256_permute2f128_ps(values, values, 0x00), lanes);
    const __m256 high = _mm256_permutevar_ps(
            _mm256_permute2f128_ps(values, values, 0x11), lanes);
    const __m256i upper = join(_mm_slli_epi32(low_half(lanes), 29),
                               _mm_slli_epi32(high_half(lanes), 29));
    return _mm256_blendv_ps(low, high, _mm256_castsi256_ps(upper));
}

}  // namespace fv_packet_avx_integers

namespace fv_packet_sse2 {

struct F8 {
    __m128 low;
    __m128 high;
};

struct I8 {
    __m128i low;
    __m128i high;
};

FV_PACKET_SSE2_INLINE F8 add_ps(F8 left, F8 right) {
    return {_mm_add_ps(left.low, right.low), _mm_add_ps(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE F8 sub_ps(F8 left, F8 right) {
    return {_mm_sub_ps(left.low, right.low), _mm_sub_ps(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE F8 mul_ps(F8 left, F8 right) {
    return {_mm_mul_ps(left.low, right.low), _mm_mul_ps(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE F8 div_ps(F8 left, F8 right) {
    return {_mm_div_ps(left.low, right.low), _mm_div_ps(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE F8 sqrt_ps(F8 value) {
    return {_mm_sqrt_ps(value.low), _mm_sqrt_ps(value.high)};
}

FV_PACKET_SSE2_INLINE F8 min_ps(F8 left, F8 right) {
    return {_mm_min_ps(left.low, right.low), _mm_min_ps(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE F8 max_ps(F8 left, F8 right) {
    return {_mm_max_ps(left.low, right.low), _mm_max_ps(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE F8 and_ps(F8 left, F8 right) {
    return {_mm_and_ps(left.low, right.low), _mm_and_ps(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE F8 andnot_ps(F8 left, F8 right) {
    return {_mm_andnot_ps(left.low, right.low), _mm_andnot_ps(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE F8 or_ps(F8 left, F8 right) {
    return {_mm_or_ps(left.low, right.low), _mm_or_ps(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE F8 xor_ps(F8 left, F8 right) {
    return {_mm_xor_ps(left.low, right.low), _mm_xor_ps(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE I8 and_si256(I8 left, I8 right) {
    return {_mm_and_si128(left.low, right.low), _mm_and_si128(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE I8 andnot_si256(I8 left, I8 right) {
    return {_mm_andnot_si128(left.low, right.low), _mm_andnot_si128(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE I8 or_si256(I8 left, I8 right) {
    return {_mm_or_si128(left.low, right.low), _mm_or_si128(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE F8 set1_ps(float value) {
    const __m128 half = _mm_set1_ps(value);
    return {half, half};
}

FV_PACKET_SSE2_INLINE F8 setzero_ps(void) {
    return {_mm_setzero_ps(), _mm_setzero_ps()};
}

FV_PACKET_SSE2_INLINE F8 load_ps(const float *values) {
    return {_mm_load_ps(values), _mm_load_ps(values + 4)};
}

FV_PACKET_SSE2_INLINE F8 loadu_ps(const float *values) {
    return {_mm_loadu_ps(values), _mm_loadu_ps(values + 4)};
}

FV_PACKET_SSE2_INLINE void store_ps(float *values, F8 value) {
    _mm_store_ps(values, value.low);
    _mm_store_ps(values + 4, value.high);
}

FV_PACKET_SSE2_INLINE void storeu_ps(float *values, F8 value) {
    _mm_storeu_ps(values, value.low);
    _mm_storeu_ps(values + 4, value.high);
}

FV_PACKET_SSE2_INLINE I8 castps_si256(F8 value) {
    return {_mm_castps_si128(value.low), _mm_castps_si128(value.high)};
}

FV_PACKET_SSE2_INLINE F8 castsi256_ps(I8 value) {
    return {_mm_castsi128_ps(value.low), _mm_castsi128_ps(value.high)};
}

FV_PACKET_SSE2_INLINE __m128 castps256_ps128(F8 value) {
    return value.low;
}

FV_PACKET_SSE2_INLINE F8 join_ps(__m128 low, __m128 high) {
    return {low, high};
}

// Four values at each of two places.
FV_PACKET_SSE2_INLINE F8 loadu2_ps(const float *low, const float *high) {
    return {_mm_loadu_ps(low), _mm_loadu_ps(high)};
}

FV_PACKET_SSE2_INLINE void storeu2_ps(float *low, float *high, F8 value) {
    _mm_storeu_ps(low, value.low);
    _mm_storeu_ps(high, value.high);
}

FV_PACKET_SSE2_INLINE F8 unpacklo_ps(F8 left, F8 right) {
    return {_mm_unpacklo_ps(left.low, right.low),
            _mm_unpacklo_ps(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE F8 unpackhi_ps(F8 left, F8 right) {
    return {_mm_unpackhi_ps(left.low, right.low),
            _mm_unpackhi_ps(left.high, right.high)};
}

// The first or the last two values of each half, left's before right's.
FV_PACKET_SSE2_INLINE F8 movelh_ps(F8 left, F8 right) {
    return {_mm_movelh_ps(left.low, right.low),
            _mm_movelh_ps(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE F8 movehl_ps(F8 left, F8 right) {
    return {_mm_movehl_ps(right.low, left.low),
            _mm_movehl_ps(right.high, left.high)};
}

// Eight bytes as integers.
FV_PACKET_SSE2_INLINE I8 lanes_epi32(const std::uint64_t &bytes) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i words = _mm_unpacklo_epi8(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(&bytes)), zero);
    return {_mm_unpacklo_epi16(words, zero), _mm_unpackhi_epi16(words, zero)};
}

// AVX2's vpermps: the values of these lanes.
FV_PACKET_SSE2_INLINE F8 pick_ps(F8 values, I8 lanes) {
    alignas(16) float from[8];
    alignas(16) int index[8];
    store_ps(from, values);
    _mm_store_si128(reinterpret_cast<__m128i *>(index), lanes.low);
    _mm_store_si128(reinterpret_cast<__m128i *>(index + 4), lanes.high);
    return {_mm_setr_ps(from[index[0]], from[index[1]],
                        from[index[2]], from[index[3]]),
            _mm_setr_ps(from[index[4]], from[index[5]],
                        from[index[6]], from[index[7]])};
}

// AVX's blendv: right where the mask's sign bit is set, else left.
FV_PACKET_SSE2_INLINE __m128 blendv4_ps(__m128 left, __m128 right, __m128 mask) {
    const __m128 select = _mm_castsi128_ps(_mm_srai_epi32(_mm_castps_si128(mask), 31));
    return _mm_or_ps(_mm_and_ps(select, right), _mm_andnot_ps(select, left));
}

FV_PACKET_SSE2_INLINE F8 blendv_ps(F8 left, F8 right, F8 mask) {
    return {blendv4_ps(left.low, right.low, mask.low), blendv4_ps(left.high, right.high, mask.high)};
}

FV_PACKET_SSE2_INLINE int movemask_ps(F8 value) {
    return _mm_movemask_ps(value.low) | (_mm_movemask_ps(value.high) << 4);
}

// AVX's compare predicates as SSE's compares (the quiet and signalling forms
// give the same lanes).
template <int Predicate>
FV_PACKET_SSE2_INLINE __m128 cmp4_ps(__m128 left, __m128 right) {
    if constexpr (Predicate == _CMP_EQ_OQ || Predicate == _CMP_EQ_OS) {
        return _mm_cmpeq_ps(left, right);
    } else if constexpr (Predicate == _CMP_LT_OS || Predicate == _CMP_LT_OQ) {
        return _mm_cmplt_ps(left, right);
    } else if constexpr (Predicate == _CMP_LE_OS || Predicate == _CMP_LE_OQ) {
        return _mm_cmple_ps(left, right);
    } else if constexpr (Predicate == _CMP_GT_OS || Predicate == _CMP_GT_OQ) {
        return _mm_cmpgt_ps(left, right);
    } else if constexpr (Predicate == _CMP_GE_OS || Predicate == _CMP_GE_OQ) {
        return _mm_cmpge_ps(left, right);
    } else if constexpr (Predicate == _CMP_NEQ_UQ || Predicate == _CMP_NEQ_US) {
        return _mm_cmpneq_ps(left, right);
    } else if constexpr (Predicate == _CMP_NLT_US || Predicate == _CMP_NLT_UQ) {
        return _mm_cmpnlt_ps(left, right);
    } else if constexpr (Predicate == _CMP_NLE_US || Predicate == _CMP_NLE_UQ) {
        return _mm_cmpnle_ps(left, right);
    } else if constexpr (Predicate == _CMP_NGT_US || Predicate == _CMP_NGT_UQ) {
        return _mm_cmpngt_ps(left, right);
    } else if constexpr (Predicate == _CMP_NGE_US || Predicate == _CMP_NGE_UQ) {
        return _mm_cmpnge_ps(left, right);
    } else if constexpr (Predicate == _CMP_UNORD_Q || Predicate == _CMP_UNORD_S) {
        return _mm_cmpunord_ps(left, right);
    } else if constexpr (Predicate == _CMP_ORD_Q || Predicate == _CMP_ORD_S) {
        return _mm_cmpord_ps(left, right);
    } else {
        static_assert(Predicate < 0, "a compare predicate the SSE2 packets do not have");
    }
}

template <int Predicate>
FV_PACKET_SSE2_INLINE F8 cmp_ps(F8 left, F8 right) {
    return {cmp4_ps<Predicate>(left.low, right.low), cmp4_ps<Predicate>(left.high, right.high)};
}

// AVX's vpermilps: each half by the same control.
template <int Control>
FV_PACKET_SSE2_INLINE F8 permute_ps(F8 value) {
    return {_mm_shuffle_ps(value.low, value.low, Control), _mm_shuffle_ps(value.high, value.high, Control)};
}

template <int Selector>
FV_PACKET_SSE2_INLINE __m128 half_of(F8 left, F8 right) {
    if constexpr ((Selector & 8) != 0) {
        return _mm_setzero_ps();
    } else if constexpr ((Selector & 3) == 0) {
        return left.low;
    } else if constexpr ((Selector & 3) == 1) {
        return left.high;
    } else if constexpr ((Selector & 3) == 2) {
        return right.low;
    } else {
        return right.high;
    }
}

// AVX's vperm2f128.
template <int Control>
FV_PACKET_SSE2_INLINE F8 permute2f128_ps(F8 left, F8 right) {
    return {half_of<(Control & 0x0f)>(left, right), half_of<((Control >> 4) & 0x0f)>(left, right)};
}

// SSE4.1's blendps: right in the lanes whose control bit is set.
template <int Control>
FV_PACKET_SSE2_INLINE __m128 blend4_ps(__m128 left, __m128 right) {
    const __m128 select = _mm_castsi128_ps(_mm_set_epi32((Control & 8) != 0 ? -1 : 0, (Control & 4) != 0 ? -1 : 0,
                                                         (Control & 2) != 0 ? -1 : 0, (Control & 1) != 0 ? -1 : 0));
    return _mm_or_ps(_mm_and_ps(select, right), _mm_andnot_ps(select, left));
}

// AVX's vblendps.
template <int Control>
FV_PACKET_SSE2_INLINE F8 blend_ps(F8 left, F8 right) {
    return {blend4_ps<(Control & 0x0f)>(left.low, right.low),
            blend4_ps<((Control >> 4) & 0x0f)>(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE I8 set1_epi32(int value) {
    const __m128i half = _mm_set1_epi32(value);
    return {half, half};
}

FV_PACKET_SSE2_INLINE I8 setr_epi32(int e0, int e1, int e2, int e3, int e4, int e5, int e6, int e7) {
    return {_mm_setr_epi32(e0, e1, e2, e3), _mm_setr_epi32(e4, e5, e6, e7)};
}

FV_PACKET_SSE2_INLINE I8 setzero_si256(void) {
    return {_mm_setzero_si128(), _mm_setzero_si128()};
}

FV_PACKET_SSE2_INLINE I8 cmpeq_epi32(I8 left, I8 right) {
    return {_mm_cmpeq_epi32(left.low, right.low), _mm_cmpeq_epi32(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE I8 cmpgt_epi32(I8 left, I8 right) {
    return {_mm_cmpgt_epi32(left.low, right.low), _mm_cmpgt_epi32(left.high, right.high)};
}

FV_PACKET_SSE2_INLINE I8 cvtps_epi32(F8 value) {
    return {_mm_cvtps_epi32(value.low), _mm_cvtps_epi32(value.high)};
}

FV_PACKET_SSE2_INLINE I8 subs_epi16(I8 left, I8 right) {
    return {_mm_subs_epi16(left.low, right.low), _mm_subs_epi16(left.high, right.high)};
}

template <int Count>
FV_PACKET_SSE2_INLINE I8 slli_epi32(I8 value) {
    return {_mm_slli_epi32(value.low, Count), _mm_slli_epi32(value.high, Count)};
}

template <int Count>
FV_PACKET_SSE2_INLINE I8 srli_epi32(I8 value) {
    return {_mm_srli_epi32(value.low, Count), _mm_srli_epi32(value.high, Count)};
}

template <int Count>
FV_PACKET_SSE2_INLINE I8 srai_epi32(I8 value) {
    return {_mm_srai_epi32(value.low, Count), _mm_srai_epi32(value.high, Count)};
}

FV_PACKET_SSE2_INLINE int movemask_epi8(I8 value) {
    return static_cast<int>(static_cast<std::uint32_t>(_mm_movemask_epi8(value.low)) |
                            (static_cast<std::uint32_t>(_mm_movemask_epi8(value.high)) << 16u));
}

}  // namespace fv_packet_sse2

#undef FV_PACKET_AVX_INLINE
#undef FV_PACKET_SSE2_INLINE

#endif
