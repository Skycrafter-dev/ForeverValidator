#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "simulation/backends/optimized_cpu/optimized_cpu_binary32_math.h"

class CFuncKeysReal;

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
    static float ConvertSpeedToKmh(float speed) noexcept {
        const double converted =
                static_cast<double>(speed) * static_cast<double>(3.6f);
        const std::uint32_t magnitude = Magnitude(speed);
        if (magnitude != 0u && magnitude < SmallestNormal) {
            return ConvertSubnormal(converted);
        }
        return OptimizedCpuBinary32FromDoubleX86Sse2(converted);
    }
    float Evaluate(float input) const noexcept {
        return Evaluate(input, isConstant_);
    }
    // The value of the interval's first key, whatever the curve's own
    // interpolation is.
    float EvaluateConstant(float input) const noexcept {
        return Evaluate(input, true);
    }
    float EvaluateSpeed(float speed) const noexcept {
        return Evaluate(ConvertSpeedToKmh(speed));
    }

private:
    static constexpr std::uint32_t SmallestNormal = 0x00800000u;
    static constexpr std::uint32_t InfinityBits = 0x7f800000u;

    // From one key to the next one. upperBound is the next key's position with
    // its tolerance.
    struct Interval {
        float upperBound = 0.0f;
        float position = 0.0f;
        float span = 0.0f;
        float value = 0.0f;
        float nextValue = 0.0f;
        bool blends = false;
        bool raisesInexact = false;
    };

    static std::uint32_t Magnitude(float value) noexcept {
        std::uint32_t bits = 0u;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits & 0x7fffffffu;
    }
    static float ConvertSubnormal(double converted) noexcept;
    float EvaluateUncommon(float input, bool constant) const noexcept;
    std::size_t FindInterval(float input) const noexcept;

    // The checks of the key tolerances leave this status behind.
    static void RaiseInexact(bool raises) noexcept {
        if (raises) {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
            float sum = 1.0f;
            const float lost = 1.0e-30f;
            __asm__ volatile("addss %1, %0" : "+x"(sum) : "x"(lost));
#else
            RaiseInexactStatus();
#endif
        }
    }
    static void RaiseInexactStatus(void) noexcept;

    float Evaluate(float input, bool constant) const noexcept {
        const std::uint32_t magnitude = Magnitude(input);
        if (!isSearchable_ ||
            (magnitude != 0u &&
             (magnitude < SmallestNormal || magnitude >= InfinityBits))) {
            return EvaluateUncommon(input, constant);
        }
        if (input < lowerBound_) {
            RaiseInexact(lowerClampRaisesInexact_);
            return intervals_.front().value;
        }
        if (input > intervals_.back().upperBound) {
            RaiseInexact(upperClampRaisesInexact_);
            return intervals_.back().nextValue;
        }
        std::size_t index = lastInterval_;
        if (input > intervals_[index].upperBound ||
            (index != 0u && input <= intervals_[index - 1u].upperBound)) {
            index = FindInterval(input);
            lastInterval_ = index;
        }
        const Interval &interval = intervals_[index];
        RaiseInexact(interval.raisesInexact);
        if (constant) {
            return interval.value;
        }
        const float blend = interval.blends
                ? (input - interval.position) / interval.span
                : 0.0f;
        return (1.0f - blend) * interval.value + blend * interval.nextValue;
    }

    const CFuncKeysReal *source_ = nullptr;
    std::vector<Interval> intervals_;
    std::uint64_t sourceStorageRevision_ = 0u;
    mutable std::size_t lastInterval_ = 0u;
    std::size_t keyCount_ = 0u;
    unsigned interpolation_ = 0u;
    float lowerBound_ = 0.0f;
    float onlyValue_ = 0.0f;
    bool isConstant_ = false;
    bool isSearchable_ = false;
    bool positionsAreNondecreasing_ = false;
    bool lowerClampRaisesInexact_ = false;
    bool upperClampRaisesInexact_ = false;
};

}  // namespace forevervalidator::simulation
