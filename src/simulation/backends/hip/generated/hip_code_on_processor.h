// Generated from src/simulation/backends/cuda/cuda_code_on_processor.h by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#ifndef FOREVERVALIDATOR_HIP_CODE_ON_PROCESSOR_H
#define FOREVERVALIDATOR_HIP_CODE_ON_PROCESSOR_H

// For a source of the processor that uses the steps of the graphics cards
// (*.cuh): the words of HIP that they are written with. Before any of them.
#if defined(__HIPCC__) || defined(__HIPCC__)
#error "only for the processor"
#endif

#include <cmath>
#include <cstdint>
#include <cstring>

#define FOREVERVALIDATOR_HIP_CODE_ON_PROCESSOR 1
#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__

namespace forevervalidator::simulation {

using std::isfinite;
using std::isnan;
using std::signbit;

inline float __uint_as_float(std::uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
inline std::uint32_t __float_as_uint(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}
inline double __longlong_as_double(long long bits) {
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
inline float __int2float_rn(std::int32_t value) {
    return static_cast<float>(value);
}
inline float __uint2float_rn(std::uint32_t value) {
    return static_cast<float>(value);
}
inline float __double2float_rn(double value) {
    return static_cast<float>(value);
}

struct uint4 {   // (the cards load 16 bytes at a time)
    std::uint32_t x, y, z, w;
};

}  // namespace forevervalidator::simulation

#endif
