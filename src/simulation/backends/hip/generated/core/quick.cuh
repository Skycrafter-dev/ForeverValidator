// Generated from src/simulation/backends/cuda/core/quick.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// Division, reciprocal and square root for values that are neither next to zero nor next to infinity: the steps of the compiler's own way,
// but without its test and its way round for the others, which take more code than the steps. Whoever calls them answers for the range:
// roots of 1e-26 and more, divisors of 1e-9 to 1e18, dividends that are zero or 1e-26 to 1e26 in size. The results are then those of the
// usual functions, a dividend of -0 over a divisor above 0 included.
//
// Where they are used, and why the range holds. "usual": the host tested the car's number (1e-9 to 1e9), else no car of the search goes this way
// (Drive::covered). "strange": tested in the pass; the tick then goes to the present kernel (MoveCar, RespondTogether return false).
// Before anything else a car takes the general way (MoveAnyCar) unless its speeds are below 1e8, and x and z of the speed in the car zero or above 1e-12
// (Faint), and the step is 1e-7 to 1e3 s.
//   move.cuh  On: the curves' spans are 1e-5 and more and their positions zero or 1e-6 and more (host), so what is divided is zero or not small, for
//             an input that is zero or not small: the speed (Faint; tested again after the ground's knocks and after the limit of the speed), a length
//             above 1e-5, a quotient of the damper (its least and its range tested by the host), speed.x squared (1e-24 and more) over 1 and more
//             SmallAsin: the root of 0.93 to 1; for other values its result is not used.   WheelTurn: the divisor is 'usual' plus a speed
//             Push: only a turn above the car's most ('usual'); strange above 1e25.   the ground's knock: 1/255 to 1 times the speed times 'sizable' over 'usual'
//             friction, slowing down, limit of the speed: squares above 1e-10 or held at 1e-20 before the root, which only a comparison sees then
//             the springs: the change over the step, strange if it is not zero but below 1e-25
//             the wheels' normals: squares above 1e-10.   the mix of the slips: a divisor above 1e-5; the difference of two such numbers is zero or above 1e-13
//             uphill: strange if not zero but below 1e-25.   in the air: held at 1e-20; the divisor is above 1e-5
//             the quaternion: strange unless its square is 1e-10 to 1e10.   the most turn: 'usual'; strange above 1e25
//   respond.cuh  every length, product and divisor is tested next to its use ('odd')
#pragma once
#include "simulation/backends/hip/generated/hip_exact_math.cuh"
namespace nearlist {
namespace quick {
#if defined(FOREVERVALIDATOR_HIP_CODE_ON_PROCESSOR) || !defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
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
// The compiler takes this for a number that it does not know: it keeps it instead of working it out again wherever it is used.
__device__ __forceinline__ void Keep([[maybe_unused]] float &number) {
#if defined(__HIP_ARCH__)
    asm volatile("" : "+f"(number));
#endif
}
__device__ __forceinline__ void Keep([[maybe_unused]] std::uint32_t &number) {
#if defined(__HIP_ARCH__)
    asm volatile("" : "+r"(number));
#endif
}
}  // namespace nearlist
