#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_VECTOR_BOX_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_VECTOR_BOX_H

// The boxes of a car's shapes as vectors.

#include "engine/core/gm_types.h"
#include "engine/rendering/plug_tree.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_binary32_math.h"

#if FOREVERVALIDATOR_INLINE_X86_BINARY32
#include <emmintrin.h>

namespace forevervalidator::simulation {

// A box as two vectors, whose fourth lanes mean nothing.
struct VectorBox {
    __m128 center;
    __m128 halfExtents;
};

inline VectorBox LoadBox(const GmBoxAligned &box) noexcept {
    const __m128 low = _mm_loadu_ps(&box.center.x);
    const __m128 high = _mm_loadu_ps(&box.center.z);
    return {low, _mm_shuffle_ps(high, high, _MM_SHUFFLE(3, 3, 2, 1))};
}

inline void SetTreeBox(CPlugTree &tree, const VectorBox &box) noexcept {
    const __m128 middle = _mm_shuffle_ps(
            box.center, box.halfExtents, _MM_SHUFFLE(0, 0, 2, 2));
    GmBoxAligned bounds;
    _mm_storeu_ps(
            &bounds.center.x,
            _mm_shuffle_ps(box.center, middle, _MM_SHUFFLE(2, 0, 1, 0)));
    _mm_storel_pi(
            reinterpret_cast<__m64 *>(&bounds.halfExtents.y),
            _mm_shuffle_ps(box.halfExtents, box.halfExtents,
                           _MM_SHUFFLE(3, 3, 2, 1)));
    tree.SetTreeBounds(bounds);
}

// The union as GmBoxAligned's, which keeps the first of two equal ends.
inline VectorBox UniteBoxes(const VectorBox &merged,
                            const VectorBox &other) noexcept {
    const __m128 half = _mm_set1_ps(0.5f);
    const __m128 minimum = _mm_min_ps(
            _mm_sub_ps(other.center, other.halfExtents),
            _mm_sub_ps(merged.center, merged.halfExtents));
    const __m128 maximum = _mm_max_ps(
            _mm_add_ps(other.center, other.halfExtents),
            _mm_add_ps(merged.center, merged.halfExtents));
    return {_mm_mul_ps(_mm_add_ps(minimum, maximum), half),
            _mm_mul_ps(_mm_sub_ps(maximum, minimum), half)};
}

inline VectorBox TransformBox(const VectorBox &box,
                              const GmIso4 &transform) noexcept {
    const auto turn = [](__m128 value, __m128 x, __m128 y, __m128 z) noexcept {
        const __m128 xy = _mm_add_ps(
                _mm_mul_ps(x, _mm_shuffle_ps(value, value, 0x00)),
                _mm_mul_ps(y, _mm_shuffle_ps(value, value, 0x55)));
        return _mm_add_ps(
                xy, _mm_mul_ps(z, _mm_shuffle_ps(value, value, 0xaa)));
    };
    const __m128 sign = _mm_set1_ps(-0.0f);
    const __m128 last = _mm_loadu_ps(&transform.rotation.basisZ.z);
    const __m128 translation =
            _mm_shuffle_ps(last, last, _MM_SHUFFLE(0, 3, 2, 1));
    const __m128 x = _mm_loadu_ps(&transform.rotation.basisX.x);
    const __m128 y = _mm_loadu_ps(&transform.rotation.basisY.x);
    const __m128 z = _mm_loadu_ps(&transform.rotation.basisZ.x);
    return {_mm_add_ps(turn(box.center, x, y, z), translation),
            turn(box.halfExtents, _mm_andnot_ps(sign, x),
                 _mm_andnot_ps(sign, y), _mm_andnot_ps(sign, z))};
}

}  // namespace forevervalidator::simulation

#endif

#endif
