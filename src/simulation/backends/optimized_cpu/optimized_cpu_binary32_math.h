#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_BINARY32_MATH_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_BINARY32_MATH_H

#include <cstdint>

#include "simulation/backends/optimized_cpu/optimized_cpu_branch_hints.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define FOREVERVALIDATOR_INLINE_X86_BINARY32 1
#include <cstring>
#include <xmmintrin.h>

#include "engine/core/binary32_math.h"
#else
#define FOREVERVALIDATOR_INLINE_X86_BINARY32 0
#endif

namespace forevervalidator::simulation {

enum class OptimizedCpuBinary32MathPath : std::uint8_t {
    Reference,
    X86Sse2,
};

// Select once outside an OptimizedCpu kernel. The native path is returned only
// while the deterministic execution scope has established a compatible
// floating-point environment.
OptimizedCpuBinary32MathPath
SelectOptimizedCpuBinary32MathPathForActiveExecution() noexcept;

// Native leaves for kernels that hoist the path branch. Call them directly
// only while the selector's X86Sse2 result remains valid. On a build without
// the supported compiler/ISA implementation, these definitions call Reference.
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
inline float OptimizedCpuBinary32FromDoubleX86Sse2(double value) noexcept {
    constexpr double MaximumFloat = 3.4028234663852885981e38;
    if (FV_UNLIKELY(!(value >= -MaximumFloat && value <= MaximumFloat))) {
        return Binary32::FromDouble(value);
    }
    return static_cast<float>(value);
}
inline float OptimizedCpuBinary32SqrtX86Sse2(float value) noexcept {
    constexpr std::uint32_t PositiveInfinityBits = 0x7f800000u;
    constexpr std::uint32_t NegativeZeroBits = 0x80000000u;
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    if (FV_UNLIKELY(bits > PositiveInfinityBits && bits != NegativeZeroBits)) {
        return CIsqrt(value);
    }
    return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(value)));
}
#else
float OptimizedCpuBinary32FromDoubleX86Sse2(double value) noexcept;
float OptimizedCpuBinary32SqrtX86Sse2(float value) noexcept;
#endif

// These names are intentionally distinct from the authoritative Binary32 and
// CI symbols. A selected Reference path always calls those original symbols;
// the native path still sends exceptional inputs through them.
float OptimizedCpuBinary32FromDouble(
        double value,
        OptimizedCpuBinary32MathPath path) noexcept;
float OptimizedCpuBinary32Sqrt(
        float value,
        OptimizedCpuBinary32MathPath path) noexcept;

}  // namespace forevervalidator::simulation

#endif
