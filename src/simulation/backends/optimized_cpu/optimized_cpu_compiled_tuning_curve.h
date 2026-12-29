#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "simulation/backends/optimized_cpu/optimized_cpu_binary32_math.h"

class CFuncKeysReal;

#if defined(_MSC_VER)
#define FV_CURVE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define FV_CURVE_INLINE inline __attribute__((always_inline))
#else
#define FV_CURVE_INLINE inline
#endif

namespace forevervalidator::simulation {

// Exact sidecar for the hot vehicle-tuning curve representation. Construction
// is allowed to allocate and precompute key tolerances; Evaluate performs no
// allocation and retains the authoritative interpolation order. It remembers
// the last interval it found, so one curve belongs to one runtime.
class OptimizedCpuCompiledTuningCurve final {
public:
    bool TryBuild(const CFuncKeysReal &curve) noexcept;
    void Clear(void) noexcept;

    bool IsFor(const CFuncKeysReal &curve) const noexcept;
    bool IsEmpty(void) const noexcept { return source_ == nullptr; }
    // Whether no finite input from zero on gives less than zero or a negative
    // zero.
    bool IsNeverNegative(void) const noexcept { return isNeverNegative_; }
    static FV_CURVE_INLINE float ConvertSpeedToKmh(float speed) noexcept {
        const double converted =
                static_cast<double>(speed) * static_cast<double>(3.6f);
        const std::uint32_t magnitude = Magnitude(speed);
        if (FV_UNLIKELY(magnitude != 0u && magnitude < SmallestNormal)) {
            return ConvertSubnormal(converted);
        }
        return OptimizedCpuBinary32FromDoubleX86Sse2(converted);
    }
    FV_CURVE_INLINE float Evaluate(float input) const noexcept {
        const std::uint32_t magnitude = Magnitude(input);
        const bool isNormal =
                magnitude - SmallestNormal < InfinityBits - SmallestNormal;
        if (FV_UNLIKELY((!isNormal && magnitude != 0u) ||
                        !(input > current_.above) ||
                        !(input <= current_.upTo))) {
            return EvaluateElsewhere(input);
        }
        RaiseInexact(current_.raisesInexact);
        if (current_.isFlat) {
            return current_.value;
        }
        const float blend = (input - current_.position) / current_.span;
        return (1.0f - blend) * current_.value + blend * current_.nextValue;
    }
    // The line that Evaluate reads for the inputs above one bound and up to
    // another one, as (1 - b) * value + b * nextValue with
    // b = (input - position) / span. No input is in the piece of an input that
    // has none.
    struct Piece {
        float above;
        float upTo;
        float position;
        float span;
        float value;
        float nextValue;
    };
    float Evaluate(float input, Piece &piece) const noexcept;
    FV_CURVE_INLINE float EvaluateSpeed(float speed) const noexcept {
        return Evaluate(ConvertSpeedToKmh(speed));
    }

private:
    static constexpr std::uint32_t SmallestNormal = 0x00800000u;
    static constexpr std::uint32_t InfinityBits = 0x7f800000u;

    // The inputs above one bound and up to another one, which a line or a
    // single value belongs to: from one key to the next one, each with its
    // tolerance, or beyond the outermost key.
    struct Interval {
        float above = 1.0f;
        float upTo = 0.0f;
        float position = 0.0f;
        float span = 1.0f;
        float value = 0.0f;
        float nextValue = 0.0f;
        bool isFlat = true;
        bool raisesInexact = false;
    };

    static std::uint32_t Magnitude(float value) noexcept {
        std::uint32_t bits = 0u;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits & 0x7fffffffu;
    }
    static float ConvertSubnormal(double converted) noexcept;
    float EvaluateElsewhere(float input) const noexcept;
    float EvaluateUncommon(float input) const noexcept;
    bool HasNoNegativeValue(void) const noexcept;

    // The checks of the key tolerances leave this status behind.
    static FV_CURVE_INLINE void RaiseInexact(bool raises) noexcept {
        if (raises) {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
            // The compiler writes the sum itself, in the instructions of the
            // function around it: an old one between AVX's costs hundreds of
            // cycles while the upper halves of the registers are in use.
            float lost = 1.0e-30f;
            __asm__ volatile("" : "+x"(lost));
            const float sum = 1.0f + lost;
            __asm__ volatile("" : : "x"(sum));
#else
            RaiseInexactStatus();
#endif
        }
    }
    static void RaiseInexactStatus(void) noexcept;

    mutable Interval current_;
    const CFuncKeysReal *source_ = nullptr;
    std::vector<Interval> intervals_;
    std::uint64_t sourceStorageRevision_ = 0u;
    std::size_t keyCount_ = 0u;
    unsigned interpolation_ = 0u;
    float onlyValue_ = 0.0f;
    bool isSearchable_ = false;
    bool positionsAreNondecreasing_ = false;
    bool isNeverNegative_ = false;
};

#undef FV_CURVE_INLINE

}  // namespace forevervalidator::simulation
