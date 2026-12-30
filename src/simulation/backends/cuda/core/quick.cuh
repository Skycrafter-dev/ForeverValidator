// Division, reciprocal and square root for values that are neither next to zero nor next to infinity: the steps of the compiler's own way,
// but without its test and its way round for the others, which take more code than the steps. Whoever calls them knows the range:
// roots of 2^-90 to 2^100, divisors of 2^-60 to 2^60, dividends that are zero or between 2^-90 and 2^90. The results are those of the
// usual functions then (a dividend of -0 with a divisor above 0 included): tests/quick_divide.cpp of the lab's notes tries the hardest dividends of every divisor.
#pragma once
#include "simulation/backends/cuda/cuda_exact_math.cuh"
namespace nearlist {
namespace quick {
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR) || !defined(__CUDACC__)
__device__ __forceinline__ float Root(float value) { return sqrtf(value); }
__device__ __forceinline__ float Inverse(float value) { return 1.0f / value; }
#else
__device__ __forceinline__ float Root(float value) {
    float near;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(near) : "f"(value));
    const float root = value * near, half = near * 0.5f;
    return fmaf(fmaf(-root, root, value), half, root);
}
__device__ __forceinline__ float Inverse(float value) {
    float near;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(near) : "f"(value));
    return fmaf(near, fmaf(-near, value, 1.0f), near);
}
#endif
__device__ __forceinline__ float InverseRoot(float value) { return Inverse(Root(value)); }
// left / right with the reciprocal of 'right' at hand
__device__ __forceinline__ float DivideBy(float left, float right, float inverse) {
    const float near = left * inverse, over = fmaf(near, right, -left);
    return fmaf(-over, inverse, near);
}
__device__ __forceinline__ float Divide(float left, float right) { return DivideBy(left, right, Inverse(right)); }
}  // namespace quick
}  // namespace nearlist
