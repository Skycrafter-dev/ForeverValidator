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
    static GM_INLINE SineCosine SineAndCosine(float input) noexcept {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
        SineCosine result;
        if (FV_LIKELY(std::fabs(input) >= SmallestFastInput &&
                      std::fabs(input) <= LargestSmallAngle &&
                      RoundSmall(input, result))) {
            return result;
        }
#endif
        return SineAndCosineOfAny(input);
    }
    static SineCosine SineAndCosineOfAny(float input) noexcept {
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
    static GM_INLINE float Arcsine(float input) noexcept {
        float result;
        return FV_LIKELY(std::fabs(input) >= SmallestFastInput &&
                         std::fabs(input) <= LargestSmallSine &&
                         Round<0x10000u>(SmallArcsine(input), result))
                ? result
                : ArcsineOfAny(input);
    }
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    // SineAndCosine(Arcsine(input)) for an input above zero. The rounded angle
    // lies next to the exact one, whose sine is the input itself, so a line
    // through that point tells both without the polynomials of the sine and
    // the cosine. With s the input, c the exact cosine and e what the rounded
    // angle is more than the exact one, the sine is s + e * c and the cosine is
    // c - e * s. For inputs up to 1/4 the terms in e * e are below 2e-14 of
    // the results, as e is less than 3e-7 of the input. False where one of the
    // roundings is too close to call.
    static GM_INLINE bool TurnOfSmallArcsine(float input,
                                             SineCosine &result) noexcept {
        if (FV_UNLIKELY(!(input >= SmallestFastInput &&
                          input <= LargestSmallSine))) {
            return false;
        }
        const ArcsineParts parts = PartsOfSmallArcsine(input);
        float angle;
        if (FV_UNLIKELY(!Round<0x10000u>(AngleOf(parts), angle))) {
            return false;
        }
        const double exact = parts.sine + parts.sine * parts.beyond;
        const double more = static_cast<double>(angle) - exact;
        const __m128d values = _mm_add_pd(
                _mm_setr_pd(parts.sine, parts.cosine - parts.cosineIsMore),
                _mm_mul_pd(_mm_set1_pd(more),
                           _mm_setr_pd(parts.cosine, -parts.sine)));
        // The series for how much the rounded cosine is more ends too early by
        // less than 2e-11.
        return RoundBoth<0x40000>(values, result);
    }
#endif
    static float ArcsineOfAny(float input) noexcept {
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
    // Up to these the polynomials are shorter.
    static constexpr float LargestSmallSine = 0.25f;
    static constexpr float LargestSmallAngle = 0.26f;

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

    // The arctangent of the sine over the cosine, which was rounded to a float.
    // That moves the angle a little, by the sine times how much more it is.
    // Neither the root nor a division holds up the polynomial, which is fitted
    // to 44 bits. How much more the cosine is only counts in its first bits.
    static GM_INLINE double SmallArcsine(float input) noexcept {
        return AngleOf(PartsOfSmallArcsine(input));
    }

    struct ArcsineParts {
        double sine;
        // The rounded one.
        double cosine;
        // The angle is the sine and this share of it more.
        double beyond;
        double cosineIsMore;
    };
    static GM_INLINE double AngleOf(const ArcsineParts &parts) noexcept {
        return parts.sine + parts.sine * (parts.beyond - parts.cosineIsMore);
    }
    static GM_INLINE ArcsineParts PartsOfSmallArcsine(float input) noexcept {
        const double sine = static_cast<double>(input);
        const double cosine = static_cast<double>(
                OptimizedCpuBinary32SqrtX86Sse2(
                        (1.0f + input) * (1.0f - input)));
        const double square = sine * sine;
        const double fourth = square * square;
        const double tail =
                (0.1666666666661904 + square * 0.07500000054825545) +
                fourth * ((0.04464275518321344 +
                           square * 0.030388851325984664) +
                          fourth * (0.022162152978502183 +
                                    square * 0.02024681502672182));
        const double more = (cosine * cosine - (1.0 - square)) *
                ((0.5 + square * 0.25) + fourth * 0.1875);
        return {sine, cosine, square * tail, more};
    }

#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    // The sine and the cosine of a small angle in two lanes, fitted to 48 bits.
    // False close to the middle between two floats.
    static GM_INLINE bool RoundSmall(float input,
                                     SineCosine &result) noexcept {
        const __m128d angle = _mm_set1_pd(static_cast<double>(input));
        const __m128d one = _mm_set1_pd(1.0);
        const __m128d square = _mm_mul_pd(angle, angle);
        const __m128d fourth = _mm_mul_pd(square, square);
        const auto line = [&](double sine, double sineRise, double cosine,
                              double cosineRise) noexcept {
            return _mm_add_pd(
                    _mm_setr_pd(sine, cosine),
                    _mm_mul_pd(square, _mm_setr_pd(sineRise, cosineRise)));
        };
        const __m128d tail = _mm_add_pd(
                line(-0.16666666666666258, 0.008333333331400227,
                     -0.4999999999999551, 0.04166666664540579),
                _mm_mul_pd(fourth,
                           line(-0.00019841255542119506,
                                2.752346889687219e-06, -0.001388887316205405,
                                2.4764355974933072e-05)));
        const __m128d start = _mm_move_sd(one, angle);
        const __m128d values = _mm_add_pd(
                start, _mm_mul_pd(_mm_mul_pd(start, square), tail));
        return RoundBoth<0x2000>(values, result);
    }

    // As Round.
    template<int Margin>
    static GM_INLINE bool RoundBoth(__m128d values,
                                    SineCosine &result) noexcept {
        const __m128 rounded = _mm_cvtpd_ps(values);
        result.sine = _mm_cvtss_f32(rounded);
        result.cosine = _mm_cvtss_f32(
                _mm_shuffle_ps(rounded, rounded, _MM_SHUFFLE(1, 1, 1, 1)));
        const __m128i fromMiddle = _mm_and_si128(
                _mm_sub_epi32(_mm_castpd_si128(values),
                              _mm_set1_epi32(0x10000000 - Margin)),
                _mm_setr_epi32(0x1fffffff, 0, 0x1fffffff, 0));
        return (_mm_movemask_pd(_mm_castsi128_pd(_mm_shuffle_epi32(
                        _mm_cmpgt_epi32(fromMiddle,
                                        _mm_set1_epi32(2 * Margin)),
                        _MM_SHUFFLE(2, 2, 0, 0))))) == 3;
    }
#endif

    // False close to the middle between two floats: the 29 bits a float has no
    // room for then say little about where the exact result lies.
    template<std::uint64_t Margin = 0x2000u>
    static bool Round(double value, float &result) noexcept {
        constexpr std::uint64_t LostBits = 0x1fffffffull;
        constexpr std::uint64_t Middle = 0x10000000ull;
        std::uint64_t bits = 0u;
        std::memcpy(&bits, &value, sizeof(bits));
        result = static_cast<float>(value);
        return ((bits - (Middle - Margin)) & LostBits) > 2u * Margin;
    }
};

}  // namespace forevervalidator::simulation
