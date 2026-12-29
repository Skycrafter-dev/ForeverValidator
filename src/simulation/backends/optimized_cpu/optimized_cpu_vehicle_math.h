#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "engine/core/binary32_math.h"
#include "engine/core/gm_inline.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_binary32_math.h"

namespace forevervalidator::simulation {

// CIsin, CIcos and CIasin for the native vehicle kernels. They evaluate shorter
// polynomials, good to more than 43 bits, and take the result only when it is
// so far from the middle between two floats that the authoritative polynomial
// rounds to the same one. The few inputs in between go to the original.
class OptimizedCpuVehicleMath final {
public:
    struct SineCosine {
        float sine;
        float cosine;
    };

    static float Sine(float input) noexcept {
        float result;
        return FV_LIKELY(IsFastAngle(input) &&
                         Round(QuadrantSine(Reduce(input)), result))
                ? result
                : CIsin(input);
    }
    static float Cosine(float input) noexcept {
        float result;
        return FV_LIKELY(IsFastAngle(input) &&
                         Round(QuadrantCosine(Reduce(input)), result))
                ? result
                : CIcos(input);
    }
    static SineCosine SineAndCosine(float input) noexcept {
        if (input == 0.0f) {
            return {0.0f, 1.0f};
        }
        if (IsFastAngle(input)) {
            const ReducedAngle reduced = Reduce(input);
            SineCosine result;
            if (FV_LIKELY(Round(QuadrantSine(reduced), result.sine) &&
                          Round(QuadrantCosine(reduced), result.cosine))) {
                return result;
            }
        }
        return {CIsin(input), CIcos(input)};
    }
    static float Arcsine(float input) noexcept {
        const float magnitude = std::fabs(input);
        if (magnitude >= SmallestFastInput && magnitude < 1.0f) {
            const float radical = OptimizedCpuBinary32SqrtX86Sse2(
                    (1.0f + input) * (1.0f - input));
            const double y = static_cast<double>(magnitude);
            const double x = static_cast<double>(radical);
            const double angle = y <= x
                    ? ArctangentUnit(y / x)
                    : HalfPi - ArctangentUnit(x / y);
            float result;
            if (FV_LIKELY(Round(angle, result))) {
                return input < 0.0f ? -result : result;
            }
        }
        return CIasin(input);
    }

private:
    static constexpr double HalfPi =
            1.57079632679489661923132169163975144;
    static constexpr double QuarterPi =
            0.785398163397448309615660845819875721;
    // Far above the inputs whose results are subnormal floats.
    static constexpr float SmallestFastInput = 1.0e-30f;
    static constexpr float LargestFastAngle = 1000000.0f;

    struct ReducedAngle {
        double value;
        unsigned quadrant;
    };

    static bool IsFastAngle(float input) noexcept {
        const float magnitude = std::fabs(input);
        return magnitude >= SmallestFastInput &&
               magnitude <= LargestFastAngle;
    }

    static ReducedAngle Reduce(float input) noexcept {
        constexpr double TwoOverPi =
                0.636619772367581343075535053490057448;
        constexpr double HalfPiHigh = 1.570796326734125614166;
        constexpr double HalfPiLow = 6.07710050650619224932e-11;
        const double value = static_cast<double>(input);
        if (std::fabs(input) < 0.785f) {
            return {value, 0u};
        }
        const double scaled = value * TwoOverPi;
        const std::int64_t nearest = scaled >= 0.0
                ? static_cast<std::int64_t>(scaled + 0.5)
                : static_cast<std::int64_t>(scaled - 0.5);
        const double count = static_cast<double>(nearest);
        return {
                (value - count * HalfPiHigh) - count * HalfPiLow,
                static_cast<unsigned>(nearest) & 3u,
        };
    }

    static double SinePolynomial(double value) noexcept {
        const double square = value * value;
        const double fourth = square * square;
        const double low = -1.0 / 6.0 + square * (1.0 / 120.0);
        const double middle = -1.0 / 5040.0 + square * (1.0 / 362880.0);
        const double high =
                -1.0 / 39916800.0 + square * (1.0 / 6227020800.0);
        return value + value * square *
                (low + fourth * (middle + fourth * high));
    }

    static double CosinePolynomial(double value) noexcept {
        const double square = value * value;
        const double fourth = square * square;
        const double low = -0.5 + square * (1.0 / 24.0);
        const double middle = -1.0 / 720.0 + square * (1.0 / 40320.0);
        const double high =
                -1.0 / 3628800.0 + square * (1.0 / 479001600.0);
        const double last = -1.0 / 87178291200.0;
        return 1.0 + square *
                (low + fourth * (middle + fourth * (high + fourth * last)));
    }

    static double QuadrantSine(const ReducedAngle &angle) noexcept {
        const double result = (angle.quadrant & 1u) == 0u
                ? SinePolynomial(angle.value)
                : CosinePolynomial(angle.value);
        return (angle.quadrant & 2u) == 0u ? result : -result;
    }

    static double QuadrantCosine(const ReducedAngle &angle) noexcept {
        const double result = (angle.quadrant & 1u) == 0u
                ? CosinePolynomial(angle.value)
                : SinePolynomial(angle.value);
        return angle.quadrant == 0u || angle.quadrant == 3u ? result : -result;
    }

    // Of a value from 0 to 1. Fitted to 48 bits.
    static GM_INLINE double ArctangentUnit(double value) noexcept {
        const bool aroundOne = value > 0.4142135623730950488;
        const double reduced = aroundOne
                ? (value - 1.0) / (value + 1.0)
                : value;
        const double square = reduced * reduced;
        const double fourth = square * square;
        const double eighth = fourth * fourth;
        const double low =
                (-0.3333333333333093 + square * 0.19999999997724885) +
                fourth * (-0.14285713930378327 +
                          square * 0.11111089649199027);
        const double high =
                (-0.09090255952394603 + square * 0.07681045198792641) +
                fourth * (-0.06550907278423747 +
                          square * 0.05168834824298723);
        const double tail = low + eighth *
                (high + eighth * -0.027232882328864717);
        const double result = reduced + reduced * square * tail;
        return aroundOne ? QuarterPi + result : result;
    }

    // False close to the middle between two floats: the 29 bits a float has no
    // room for then say little about where the exact result lies.
    static bool Round(double value, float &result) noexcept {
        constexpr std::uint64_t LostBits = 0x1fffffffull;
        constexpr std::uint64_t Middle = 0x10000000ull;
        constexpr std::uint64_t Margin = 0x2000ull;
        std::uint64_t bits = 0u;
        std::memcpy(&bits, &value, sizeof(bits));
        result = static_cast<float>(value);
        return ((bits - (Middle - Margin)) & LostBits) > 2u * Margin;
    }
};

}  // namespace forevervalidator::simulation
