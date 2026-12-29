#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_BODY_TURN_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_BODY_TURN_H

// A body's rotation after a step.

#include "engine/core/gm_inline.h"
#include "engine/core/gm_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vector3.h"

namespace forevervalidator::simulation {

// The rotation the body will have after dt if nothing else turns it.
// Calculated before the forces are, so that it is there when they are.
struct OptimizedCpuBodyTurn {
    GmQuat from;
    OptimizedCpuVector3 angularSpeed;
    float dt;
    GmQuat quat;
    OptimizedCpuColumns3 rotation;
};

#if FOREVERVALIDATOR_INLINE_X86_BINARY32
#define FV_PICK(vector, a, b, c, d) \
    _mm_shuffle_ps(vector, vector, _MM_SHUFFLE(d, c, b, a))

// The rotation after dt: the quaternion's lanes are w, x, y and z.
GM_INLINE void CompleteTurn(OptimizedCpuBodyTurn &turn) {
    const __m128 quat = _mm_loadu_ps(&turn.from.w);
    const __m128 speed = turn.angularSpeed.lanes;
    const __m128 first = _mm_xor_ps(
            _mm_mul_ps(FV_PICK(quat, 1, 0, 0, 2), FV_PICK(speed, 0, 0, 1, 0)),
            _mm_setr_ps(-0.0f, 0.0f, 0.0f, 0.0f));
    const __m128 second = _mm_xor_ps(
            _mm_mul_ps(FV_PICK(quat, 2, 3, 3, 1), FV_PICK(speed, 1, 1, 0, 1)),
            _mm_setr_ps(-0.0f, 0.0f, -0.0f, -0.0f));
    const __m128 third = _mm_xor_ps(
            _mm_mul_ps(FV_PICK(quat, 3, 2, 1, 0), FV_PICK(speed, 2, 2, 2, 2)),
            _mm_setr_ps(-0.0f, -0.0f, 0.0f, 0.0f));
    const __m128 derivative =
            _mm_mul_ps(_mm_add_ps(_mm_add_ps(first, second), third),
                       _mm_set1_ps(0.5f));
    const __m128 turned =
            _mm_add_ps(_mm_mul_ps(derivative, _mm_set1_ps(turn.dt)), quat);
    const __m128 squares = _mm_mul_ps(turned, turned);
    const float lengthSquared = _mm_cvtss_f32(_mm_add_ss(
            _mm_add_ss(_mm_add_ss(squares, FV_PICK(squares, 1, 1, 1, 1)),
                       _mm_movehl_ps(squares, squares)),
            FV_PICK(squares, 3, 3, 3, 3)));
    const __m128 unit = _mm_mul_ps(
            turned, _mm_set1_ps(OptimizedCpuInverseSqrt(lengthSquared)));

    // GmMat3::Set. The lanes of xyz are x, y, z and w.
    const __m128 xyz = FV_PICK(unit, 1, 2, 3, 0);
    const __m128 twice = _mm_mul_ps(xyz, _mm_set1_ps(2.0f));
    const __m128 squared = _mm_mul_ps(xyz, twice);
    const __m128 mixed =
            _mm_mul_ps(FV_PICK(xyz, 1, 0, 0, 3), FV_PICK(twice, 2, 2, 1, 3));
    const __m128 withW = _mm_mul_ps(FV_PICK(unit, 0, 0, 0, 0), twice);
    const __m128 diagonal = _mm_sub_ps(
            _mm_sub_ps(_mm_set1_ps(1.0f), FV_PICK(squared, 1, 0, 0, 3)),
            FV_PICK(squared, 2, 2, 1, 3));
    const __m128 sum = _mm_add_ps(mixed, withW);
    const __m128 difference = _mm_sub_ps(mixed, withW);
    _mm_storeu_ps(&turn.quat.w, unit);
    turn.rotation.x.lanes = _mm_shuffle_ps(
            _mm_shuffle_ps(diagonal, sum, _MM_SHUFFLE(2, 2, 0, 0)), difference,
            _MM_SHUFFLE(1, 1, 2, 0));
    turn.rotation.y.lanes = _mm_shuffle_ps(
            _mm_shuffle_ps(difference, diagonal, _MM_SHUFFLE(1, 1, 2, 2)), sum,
            _MM_SHUFFLE(0, 0, 2, 0));
    turn.rotation.z.lanes = _mm_shuffle_ps(
            _mm_shuffle_ps(sum, difference, _MM_SHUFFLE(0, 0, 1, 1)), diagonal,
            _MM_SHUFFLE(2, 2, 2, 0));
}

#undef FV_PICK
#else
GM_INLINE void CompleteTurn(OptimizedCpuBodyTurn &turn) {
    const GmQuat quat = turn.from;
    const float speedX = turn.angularSpeed.X();
    const float speedY = turn.angularSpeed.Y();
    const float speedZ = turn.angularSpeed.Z();
    const float half = 0.5f;
    const float derivativeW =
            ((-speedX * quat.x - speedY * quat.y) - quat.z * speedZ) * half;
    const float derivativeX =
            ((quat.w * speedX + speedY * quat.z) - quat.y * speedZ) * half;
    const float derivativeY =
            ((speedY * quat.w - quat.z * speedX) + speedZ * quat.x) * half;
    const float derivativeZ =
            ((quat.y * speedX - speedY * quat.x) + quat.w * speedZ) * half;
    const GmQuat turned = {
            derivativeW * turn.dt + quat.w,
            derivativeX * turn.dt + quat.x,
            derivativeY * turn.dt + quat.y,
            derivativeZ * turn.dt + quat.z,
    };
    const float lengthSquared =
            ((turned.x * turned.x + turned.w * turned.w) +
             turned.y * turned.y) +
            turned.z * turned.z;
    const float inverseLength = OptimizedCpuInverseSqrt(lengthSquared);
    turn.quat = {turned.w * inverseLength, turned.x * inverseLength,
                 turned.y * inverseLength, turned.z * inverseLength};
    GmMat3 rotation;
    rotation.Set(turn.quat);
    turn.rotation = OptimizedCpuColumns3::Of(rotation);
}
#endif

}  // namespace forevervalidator::simulation

#endif
