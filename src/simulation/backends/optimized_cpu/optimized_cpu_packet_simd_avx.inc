// Eight-lane packet operations on AVX registers, for a kernel included after
// it (optimized_cpu_ellipsoid_mesh_packet_kernel.inc,
// optimized_cpu_direct_lane_kernel.inc). AVX2 uses its own integer
// instructions; AVX (FV_PACKET_AVX_INTEGERS defined) does the same integer
// operations on the two 128-bit halves, with the same results.
// optimized_cpu_packet_simd_undef.inc undoes it.

#define V8F __m256
#define V8I __m256i

#define V8_add_ps _mm256_add_ps
#define V8_sub_ps _mm256_sub_ps
#define V8_mul_ps _mm256_mul_ps
#define V8_div_ps _mm256_div_ps
// For what need not be the same on every processor only: a * b + c and
// a * b - c, rounded once with FV_PACKET_FUSED.
#if defined(FV_PACKET_FUSED)
#define V8_fmadd_ps _mm256_fmadd_ps
#define V8_fmsub_ps _mm256_fmsub_ps
#define V8_fnmadd_ps _mm256_fnmadd_ps
#define V4_fmadd_ps _mm_fmadd_ps
#else
#define V8_fmadd_ps(a, b, c) _mm256_add_ps(_mm256_mul_ps(a, b), c)
#define V8_fmsub_ps(a, b, c) _mm256_sub_ps(_mm256_mul_ps(a, b), c)
#define V8_fnmadd_ps(a, b, c) _mm256_sub_ps(c, _mm256_mul_ps(a, b))
#define V4_fmadd_ps(a, b, c) _mm_add_ps(_mm_mul_ps(a, b), c)
#endif
#define V8_sqrt_ps _mm256_sqrt_ps
#define V8_min_ps _mm256_min_ps
#define V8_max_ps _mm256_max_ps
#define V8_and_ps _mm256_and_ps
#define V8_andnot_ps _mm256_andnot_ps
#define V8_or_ps _mm256_or_ps
#define V8_xor_ps _mm256_xor_ps
#define V8_set1_ps _mm256_set1_ps
// Of a value in memory, by the load itself.
#define V8_every_ps(value) _mm256_broadcast_ss(&(value))
#define V8_setzero_ps _mm256_setzero_ps
#define V8_load_ps _mm256_load_ps
#define V8_loadu_ps _mm256_loadu_ps
#define V8_store_ps _mm256_store_ps
#define V8_storeu_ps _mm256_storeu_ps
#define V8_blendv_ps _mm256_blendv_ps
#define V8_blend_ps(a, b, control) _mm256_blend_ps(a, b, control)
#define V8_movemask_ps _mm256_movemask_ps
#define V8_cmp_ps(a, b, predicate) _mm256_cmp_ps(a, b, predicate)
#define V8_permute_ps(a, control) _mm256_permute_ps(a, control)
#define V8_permute2f128_ps(a, b, control) _mm256_permute2f128_ps(a, b, control)
#define V8_castps256_ps128 _mm256_castps256_ps128
#define V8_low_ps _mm256_castps256_ps128
#define V8_high_ps(value) _mm256_extractf128_ps(value, 1)
#define V8_join_ps(low, high) _mm256_insertf128_ps(_mm256_castps128_ps256(low), high, 1)
#define V8_loadu2_ps(low, high) _mm256_loadu2_m128(high, low)
#define V8_storeu2_ps(low, high, value) _mm256_storeu2_m128(high, low, value)
#define V8_unpacklo_ps _mm256_unpacklo_ps
#define V8_unpackhi_ps _mm256_unpackhi_ps
#define V8_movelh_ps(a, b) _mm256_shuffle_ps(a, b, _MM_SHUFFLE(1, 0, 1, 0))
#define V8_movehl_ps(a, b) _mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 2, 3, 2))
#define V8_castps_si256 _mm256_castps_si256
#define V8_castsi256_ps _mm256_castsi256_ps
#define V8_set1_epi32 _mm256_set1_epi32
#define V8_cvtps_epi32 _mm256_cvtps_epi32
#define V8_setr_epi32 _mm256_setr_epi32
#define V8_setzero_si256 _mm256_setzero_si256
#define V4_cmp_ps(a, b, predicate) _mm_cmp_ps(a, b, predicate)
#define V4_blend_ps(a, b, control) _mm_blend_ps(a, b, control)

#if defined(FV_PACKET_AVX_INTEGERS)
#define V8_and_si256 fv_packet_avx_integers::and_si256
#define V8_andnot_si256 fv_packet_avx_integers::andnot_si256
#define V8_or_si256 fv_packet_avx_integers::or_si256
#define V8_cmpeq_epi32 fv_packet_avx_integers::cmpeq_epi32
#define V8_cmpgt_epi32 fv_packet_avx_integers::cmpgt_epi32
#define V8_subs_epi16 fv_packet_avx_integers::subs_epi16
#define V8_slli_epi32(a, count) fv_packet_avx_integers::slli_epi32<count>(a)
#define V8_srli_epi32(a, count) fv_packet_avx_integers::srli_epi32<count>(a)
#define V8_srai_epi32(a, count) fv_packet_avx_integers::srai_epi32<count>(a)
#define V8_movemask_epi8 fv_packet_avx_integers::movemask_epi8
#define V8_pick_ps fv_packet_avx_integers::pick_ps
#define V8_lanes_epi32 fv_packet_avx_integers::lanes_epi32
#else
#define V8_and_si256 _mm256_and_si256
#define V8_andnot_si256 _mm256_andnot_si256
#define V8_or_si256 _mm256_or_si256
#define V8_cmpeq_epi32 _mm256_cmpeq_epi32
#define V8_cmpgt_epi32 _mm256_cmpgt_epi32
#define V8_subs_epi16 _mm256_subs_epi16
#define V8_slli_epi32(a, count) _mm256_slli_epi32(a, count)
#define V8_srli_epi32(a, count) _mm256_srli_epi32(a, count)
#define V8_srai_epi32(a, count) _mm256_srai_epi32(a, count)
#define V8_movemask_epi8 _mm256_movemask_epi8
#define V8_pick_ps(values, lanes) _mm256_permutevar8x32_ps(values, lanes)
#define V8_lanes_epi32(bytes) \
    _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(&(bytes))))
#endif
