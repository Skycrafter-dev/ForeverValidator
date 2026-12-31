// Generated from src/simulation/backends/cuda/cuda_msvc_compat.h by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The GPU engine with nvcc and cl.exe as the host compiler (Windows): the GCC builtins and attributes
// their sources spell, for both of nvcc's passes. Force-included there (CMakeLists.txt); nothing
// elsewhere. (__builtin_assume_aligned is nvcc's own with every host compiler.)
#ifndef FOREVERVALIDATOR_HIP_MSVC_COMPAT_H
#define FOREVERVALIDATOR_HIP_MSVC_COMPAT_H

#if defined(_MSC_VER) && !defined(__clang__)

#include <cmath>
#include <cstddef>
#include <cstring>
#include <intrin.h>
#include <limits>

// (the C library spells it as a double too large for a float: an error in a constant, a warning elsewhere)
#undef INFINITY
#define INFINITY (std::numeric_limits<float>::infinity())

#define __attribute__(x)
#define __builtin_expect(e, v) (e)
#define __builtin_fabsf(x) fabsf(x)
#define __builtin_sqrtf(x) sqrtf(x)
#define __builtin_inff() HUGE_VALF
#define __builtin_memcpy memcpy
#define __builtin_prefetch(...) ((void)0)

__host__ __device__ inline int FvBuiltinCtz(unsigned x) {
#if defined(__HIP_ARCH__)
    return __ffs(static_cast<int>(x)) - 1;
#else
    unsigned long index = 0;
    _BitScanForward(&index, x);
    return static_cast<int>(index);
#endif
}
__host__ __device__ inline int FvBuiltinPopcount(unsigned x) {
#if defined(__HIP_ARCH__)
    return __popc(x);
#else
    return static_cast<int>(__popcnt(x));
#endif
}
#define __builtin_ctz(x) FvBuiltinCtz(static_cast<unsigned>(x))
#define __builtin_popcount(x) FvBuiltinPopcount(static_cast<unsigned>(x))

#endif

#endif
