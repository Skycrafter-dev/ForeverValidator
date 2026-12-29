#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_VECTOR3_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_VECTOR3_H

// Three floats that are calculated together, each as it would be alone. The
// fourth lane holds what the inputs left there and is never stored.

#include <cmath>
#include <cstdint>
#include <cstring>

#include "engine/core/binary32_math.h"
#include "engine/core/gm_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_binary32_math.h"

#if FOREVERVALIDATOR_INLINE_X86_BINARY32
#include <emmintrin.h>
#endif

namespace forevervalidator::simulation {

struct OptimizedCpuVector3 {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    __m128 lanes;

    static GM_INLINE OptimizedCpuVector3 Zero(void) noexcept {
        return {_mm_setzero_ps()};
    }
    static GM_INLINE OptimizedCpuVector3 Of(const GmVec3 &value) noexcept {
        return {_mm_movelh_ps(
                _mm_loadl_pi(_mm_setzero_ps(),
                             reinterpret_cast<const __m64 *>(&value.x)),
                _mm_load_ss(&value.z))};
    }
    static GM_INLINE OptimizedCpuVector3 Of(
            float x, float y, float z) noexcept {
        return {_mm_setr_ps(x, y, z, 0.0f)};
    }
    static GM_INLINE OptimizedCpuVector3 Repeat(float value) noexcept {
        return {_mm_set1_ps(value)};
    }
    GM_INLINE void Store(GmVec3 &value) const noexcept {
        _mm_storel_pi(reinterpret_cast<__m64 *>(&value.x), lanes);
        _mm_store_ss(&value.z, _mm_movehl_ps(lanes, lanes));
    }
    GM_INLINE bool IsSame(OptimizedCpuVector3 other) const noexcept {
        const __m128i equal = _mm_cmpeq_epi32(_mm_castps_si128(lanes),
                                              _mm_castps_si128(other.lanes));
        return (_mm_movemask_ps(_mm_castsi128_ps(equal)) & 7) == 7;
    }
    GM_INLINE bool HasNoZero(void) const noexcept {
        return (_mm_movemask_ps(_mm_cmpeq_ps(lanes, _mm_setzero_ps())) & 7) ==
               0;
    }
    GM_INLINE bool IsFinite(void) const noexcept {
        const __m128 none = _mm_sub_ps(lanes, lanes);
        return (_mm_movemask_ps(_mm_cmpeq_ps(none, _mm_setzero_ps())) & 7) == 7;
    }
    GM_INLINE float X(void) const noexcept { return _mm_cvtss_f32(lanes); }
    GM_INLINE float Y(void) const noexcept {
        return _mm_cvtss_f32(
                _mm_shuffle_ps(lanes, lanes, _MM_SHUFFLE(3, 1, 1, 1)));
    }
    GM_INLINE float Z(void) const noexcept {
        return _mm_cvtss_f32(_mm_movehl_ps(lanes, lanes));
    }
    GM_INLINE OptimizedCpuVector3 RepeatX(void) const noexcept {
        return {_mm_shuffle_ps(lanes, lanes, _MM_SHUFFLE(0, 0, 0, 0))};
    }
    GM_INLINE OptimizedCpuVector3 RepeatY(void) const noexcept {
        return {_mm_shuffle_ps(lanes, lanes, _MM_SHUFFLE(1, 1, 1, 1))};
    }
    GM_INLINE OptimizedCpuVector3 RepeatZ(void) const noexcept {
        return {_mm_shuffle_ps(lanes, lanes, _MM_SHUFFLE(2, 2, 2, 2))};
    }
    GM_INLINE OptimizedCpuVector3 YZX(void) const noexcept {
        return {_mm_shuffle_ps(lanes, lanes, _MM_SHUFFLE(3, 0, 2, 1))};
    }
    GM_INLINE OptimizedCpuVector3 ZXY(void) const noexcept {
        return {_mm_shuffle_ps(lanes, lanes, _MM_SHUFFLE(3, 1, 0, 2))};
    }
    GM_INLINE OptimizedCpuVector3 Negated(void) const noexcept {
        return {_mm_xor_ps(lanes, _mm_set1_ps(-0.0f))};
    }
    friend GM_INLINE OptimizedCpuVector3 operator+(
            OptimizedCpuVector3 left, OptimizedCpuVector3 right) noexcept {
        return {_mm_add_ps(left.lanes, right.lanes)};
    }
    friend GM_INLINE OptimizedCpuVector3 operator-(
            OptimizedCpuVector3 left, OptimizedCpuVector3 right) noexcept {
        return {_mm_sub_ps(left.lanes, right.lanes)};
    }
    friend GM_INLINE OptimizedCpuVector3 operator*(
            OptimizedCpuVector3 left, OptimizedCpuVector3 right) noexcept {
        return {_mm_mul_ps(left.lanes, right.lanes)};
    }
    // Whether all nine lie between minus and plus the most of each vector. Not
    // with a NaN.
    static GM_INLINE bool AreWithin(
            OptimizedCpuVector3 a, OptimizedCpuVector3 mostOfA,
            OptimizedCpuVector3 b, OptimizedCpuVector3 mostOfB,
            OptimizedCpuVector3 c, OptimizedCpuVector3 mostOfC) noexcept {
        const __m128 number = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
        const __m128 inside = _mm_and_ps(
                _mm_and_ps(
                        _mm_cmple_ps(_mm_and_ps(a.lanes, number),
                                     mostOfA.lanes),
                        _mm_cmple_ps(_mm_and_ps(b.lanes, number),
                                     mostOfB.lanes)),
                _mm_cmple_ps(_mm_and_ps(c.lanes, number), mostOfC.lanes));
        return (_mm_movemask_ps(inside) & 7) == 7;
    }
#else
    float x;
    float y;
    float z;

    static GM_INLINE OptimizedCpuVector3 Zero(void) noexcept {
        return {0.0f, 0.0f, 0.0f};
    }
    static GM_INLINE OptimizedCpuVector3 Of(const GmVec3 &value) noexcept {
        return {value.x, value.y, value.z};
    }
    static GM_INLINE OptimizedCpuVector3 Of(
            float x, float y, float z) noexcept {
        return {x, y, z};
    }
    static GM_INLINE OptimizedCpuVector3 Repeat(float value) noexcept {
        return {value, value, value};
    }
    GM_INLINE void Store(GmVec3 &value) const noexcept { value = {x, y, z}; }
    GM_INLINE bool IsSame(OptimizedCpuVector3 other) const noexcept {
        return Binary32::HaveSameEncoding(x, other.x) &&
               Binary32::HaveSameEncoding(y, other.y) &&
               Binary32::HaveSameEncoding(z, other.z);
    }
    GM_INLINE bool HasNoZero(void) const noexcept {
        return x != 0.0f && y != 0.0f && z != 0.0f;
    }
    GM_INLINE bool IsFinite(void) const noexcept {
        return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
    }
    GM_INLINE float X(void) const noexcept { return x; }
    GM_INLINE float Y(void) const noexcept { return y; }
    GM_INLINE float Z(void) const noexcept { return z; }
    GM_INLINE OptimizedCpuVector3 RepeatX(void) const noexcept {
        return {x, x, x};
    }
    GM_INLINE OptimizedCpuVector3 RepeatY(void) const noexcept {
        return {y, y, y};
    }
    GM_INLINE OptimizedCpuVector3 RepeatZ(void) const noexcept {
        return {z, z, z};
    }
    GM_INLINE OptimizedCpuVector3 YZX(void) const noexcept {
        return {y, z, x};
    }
    GM_INLINE OptimizedCpuVector3 ZXY(void) const noexcept {
        return {z, x, y};
    }
    GM_INLINE OptimizedCpuVector3 Negated(void) const noexcept {
        return {-x, -y, -z};
    }
    friend GM_INLINE OptimizedCpuVector3 operator+(
            OptimizedCpuVector3 left, OptimizedCpuVector3 right) noexcept {
        return {left.x + right.x, left.y + right.y, left.z + right.z};
    }
    friend GM_INLINE OptimizedCpuVector3 operator-(
            OptimizedCpuVector3 left, OptimizedCpuVector3 right) noexcept {
        return {left.x - right.x, left.y - right.y, left.z - right.z};
    }
    friend GM_INLINE OptimizedCpuVector3 operator*(
            OptimizedCpuVector3 left, OptimizedCpuVector3 right) noexcept {
        return {left.x * right.x, left.y * right.y, left.z * right.z};
    }
#endif
};

GM_INLINE OptimizedCpuVector3 operator*(OptimizedCpuVector3 value,
                                        float scale) noexcept {
    return value * OptimizedCpuVector3::Repeat(scale);
}

// (x * x + y * y) + z * z, as GmMath::Dot.
GM_INLINE float Dot(OptimizedCpuVector3 left,
                    OptimizedCpuVector3 right) noexcept {
    const OptimizedCpuVector3 products = left * right;
    return (products.X() + products.Y()) + products.Z();
}

GM_INLINE OptimizedCpuVector3 Cross(OptimizedCpuVector3 left,
                                    OptimizedCpuVector3 right) noexcept {
    return left.YZX() * right.ZXY() - left.ZXY() * right.YZX();
}

// The columns of a matrix that directions are multiplied by.
struct OptimizedCpuColumns3 {
    OptimizedCpuVector3 x;
    OptimizedCpuVector3 y;
    OptimizedCpuVector3 z;

    static GM_INLINE OptimizedCpuColumns3 Of(const GmMat3 &matrix) noexcept {
        return {OptimizedCpuVector3::Of(matrix.basisX),
                OptimizedCpuVector3::Of(matrix.basisY),
                OptimizedCpuVector3::Of(matrix.basisZ)};
    }
    GM_INLINE OptimizedCpuColumns3 Transposed(void) const noexcept {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
        const __m128 lowXy = _mm_unpacklo_ps(x.lanes, y.lanes);
        const __m128 highXy = _mm_unpackhi_ps(x.lanes, y.lanes);
        return {{_mm_movelh_ps(lowXy, z.lanes)},
                {_mm_shuffle_ps(lowXy, z.lanes, _MM_SHUFFLE(3, 1, 3, 2))},
                {_mm_shuffle_ps(highXy, z.lanes, _MM_SHUFFLE(3, 2, 1, 0))}};
#else
        return {{x.x, y.x, z.x}, {x.y, y.y, z.y}, {x.z, y.z, z.z}};
#endif
    }
    // Each component is GmMath::Dot of the matrix' row and the direction.
    GM_INLINE OptimizedCpuVector3 Transform(
            OptimizedCpuVector3 direction) const noexcept {
        return (x * direction.RepeatX() + y * direction.RepeatY()) +
               z * direction.RepeatZ();
    }
};

// 1.0f / CIsqrt(value). Of a value close to one, as the squared length of a
// turned unit vector is, both roundings follow from the distance to one in
// last places. Compared with the original for every float in that range.
GM_INLINE float OptimizedCpuInverseSqrt(float value) noexcept {
    std::int32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    constexpr std::int32_t One = 0x3f800000;
    const std::int32_t places =
            static_cast<std::int32_t>(static_cast<std::uint32_t>(bits) -
                                      static_cast<std::uint32_t>(One));
    if (places >= -8190 && places <= 2897) {
        const std::int32_t above = One - (places & ~1);
        const std::int32_t below = One + ((3 - places) >> 2);
        const std::int32_t inverse = places < 0 ? below : above;
        float result;
        std::memcpy(&result, &inverse, sizeof(result));
        return result;
    }
    return 1.0f / OptimizedCpuBinary32SqrtX86Sse2(value);
}

}  // namespace forevervalidator::simulation

#endif
