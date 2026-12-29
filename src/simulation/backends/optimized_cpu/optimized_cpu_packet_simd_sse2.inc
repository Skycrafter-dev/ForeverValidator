// Eight-lane packet operations on two SSE2 registers each (every x86-64
// processor), for a kernel included after it: each operation the AVX form
// does, lane by lane, with the same results.
// optimized_cpu_packet_simd_undef.inc undoes it.

#define V8F fv_packet_sse2::F8
#define V8I fv_packet_sse2::I8

#define V8_add_ps fv_packet_sse2::add_ps
#define V8_sub_ps fv_packet_sse2::sub_ps
#define V8_mul_ps fv_packet_sse2::mul_ps
#define V8_div_ps fv_packet_sse2::div_ps
#define V8_fmadd_ps(a, b, c) fv_packet_sse2::add_ps(fv_packet_sse2::mul_ps(a, b), c)
#define V8_fmsub_ps(a, b, c) fv_packet_sse2::sub_ps(fv_packet_sse2::mul_ps(a, b), c)
#define V8_fnmadd_ps(a, b, c) fv_packet_sse2::sub_ps(c, fv_packet_sse2::mul_ps(a, b))
#define V8_sqrt_ps fv_packet_sse2::sqrt_ps
#define V8_min_ps fv_packet_sse2::min_ps
#define V8_max_ps fv_packet_sse2::max_ps
#define V8_and_ps fv_packet_sse2::and_ps
#define V8_andnot_ps fv_packet_sse2::andnot_ps
#define V8_or_ps fv_packet_sse2::or_ps
#define V8_xor_ps fv_packet_sse2::xor_ps
#define V8_set1_ps fv_packet_sse2::set1_ps
#define V8_every_ps V8_set1_ps
#define V8_setzero_ps fv_packet_sse2::setzero_ps
#define V8_load_ps fv_packet_sse2::load_ps
#define V8_loadu_ps fv_packet_sse2::loadu_ps
#define V8_store_ps fv_packet_sse2::store_ps
#define V8_storeu_ps fv_packet_sse2::storeu_ps
#define V8_blendv_ps fv_packet_sse2::blendv_ps
#define V8_movemask_ps fv_packet_sse2::movemask_ps
#define V8_cmp_ps(a, b, predicate) fv_packet_sse2::cmp_ps<predicate>(a, b)
#define V8_permute_ps(a, control) fv_packet_sse2::permute_ps<control>(a)
#define V8_permute2f128_ps(a, b, control) fv_packet_sse2::permute2f128_ps<control>(a, b)
#define V8_castps256_ps128 fv_packet_sse2::castps256_ps128
#define V8_low_ps(value) (value).low
#define V8_high_ps(value) (value).high
#define V8_join_ps fv_packet_sse2::join_ps
#define V8_pick_ps fv_packet_sse2::pick_ps
#define V8_lanes_epi32 fv_packet_sse2::lanes_epi32
#define V8_loadu2_ps fv_packet_sse2::loadu2_ps
#define V8_storeu2_ps fv_packet_sse2::storeu2_ps
#define V8_unpacklo_ps fv_packet_sse2::unpacklo_ps
#define V8_unpackhi_ps fv_packet_sse2::unpackhi_ps
#define V8_movelh_ps fv_packet_sse2::movelh_ps
#define V8_movehl_ps fv_packet_sse2::movehl_ps
#define V8_castps_si256 fv_packet_sse2::castps_si256
#define V8_castsi256_ps fv_packet_sse2::castsi256_ps
#define V8_set1_epi32 fv_packet_sse2::set1_epi32
#define V8_setr_epi32 fv_packet_sse2::setr_epi32
#define V8_setzero_si256 fv_packet_sse2::setzero_si256
#define V8_and_si256 fv_packet_sse2::and_si256
#define V8_andnot_si256 fv_packet_sse2::andnot_si256
#define V8_or_si256 fv_packet_sse2::or_si256
#define V8_cmpeq_epi32 fv_packet_sse2::cmpeq_epi32
#define V8_cmpgt_epi32 fv_packet_sse2::cmpgt_epi32
#define V8_cvtps_epi32 fv_packet_sse2::cvtps_epi32
#define V8_subs_epi16 fv_packet_sse2::subs_epi16
#define V8_slli_epi32(a, count) fv_packet_sse2::slli_epi32<count>(a)
#define V8_srli_epi32(a, count) fv_packet_sse2::srli_epi32<count>(a)
#define V8_srai_epi32(a, count) fv_packet_sse2::srai_epi32<count>(a)
#define V8_movemask_epi8 fv_packet_sse2::movemask_epi8
#define V8_blend_ps(a, b, control) fv_packet_sse2::blend_ps<control>(a, b)
#define V4_fmadd_ps(a, b, c) _mm_add_ps(_mm_mul_ps(a, b), c)
#define V4_cmp_ps(a, b, predicate) fv_packet_sse2::cmp4_ps<predicate>(a, b)
#define V4_blend_ps(a, b, control) fv_packet_sse2::blend4_ps<control>(a, b)
