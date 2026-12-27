#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_MATH_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_MATH_H

#include <cmath>
#include <cstdint>
#include <cstring>

#include "engine/scripts/script_program.h"

// Arithmetic of scripts, the same on every processor and graphics card: only
// operations that IEEE 754 defines. The game keeps the processor at 24 bits of
// precision, also for numbers of 64 bits.
namespace forevervalidator::scripts::math {

FV_SCRIPT_HD inline std::uint32_t BitsOf(float value) {
    std::uint32_t bits = 0u;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

FV_SCRIPT_HD inline float FloatOf(std::uint32_t bits) {
    float value = 0.0f;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

FV_SCRIPT_HD inline std::uint64_t BitsOf(double value) {
    std::uint64_t bits = 0u;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

FV_SCRIPT_HD inline double DoubleOf(std::uint64_t bits) {
    double value = 0.0;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

FV_SCRIPT_HD inline bool IsNaN(double value) { return value != value; }

FV_SCRIPT_HD inline double Infinity() {
    return DoubleOf(std::uint64_t{0x7ff0000000000000u});
}

FV_SCRIPT_HD inline double NotANumber() {
    return DoubleOf(std::uint64_t{0xfff8000000000000u});
}

FV_SCRIPT_HD inline double Magnitude(double value) {
    return DoubleOf(BitsOf(value) & 0x7fffffffffffffffu);
}

FV_SCRIPT_HD inline bool IsNegative(double value) {
    return (BitsOf(value) >> 63u) != 0u;
}

FV_SCRIPT_HD inline bool IsFinite(double value) {
    return Magnitude(value) < Infinity();
}

// Rounds to 24 bits, ties to even, with the exponents of a double.
FV_SCRIPT_HD inline double Round24(double value) {
    constexpr std::uint64_t dropped = (std::uint64_t{1} << 29u) - 1u;
    constexpr std::uint64_t half = std::uint64_t{1} << 28u;
    std::uint64_t bits = BitsOf(value);
    if (!IsFinite(value)) return value;
    const std::uint64_t rest = bits & dropped;
    bits &= ~dropped;
    if (rest > half || (rest == half && (bits & (dropped + 1u)) != 0u)) {
        bits += dropped + 1u;
    }
    return DoubleOf(bits);
}

// As the processor converts: what does not fit gives the smallest number.
FV_SCRIPT_HD inline std::int32_t ToInt32(double value) {
    if (!(value > -2147483649.0 && value < 2147483648.0)) {
        return -2147483647 - 1;
    }
    return static_cast<std::int32_t>(value);
}

FV_SCRIPT_HD inline std::int64_t ToInt64(double value) {
    if (!(value >= -9223372036854775808.0 && value < 9223372036854775808.0)) {
        return -9223372036854775807 - 1;
    }
    return static_cast<std::int64_t>(value);
}

FV_SCRIPT_HD inline double Whole(double value) {
    constexpr double allWhole = 4503599627370496.0;
    if (!(Magnitude(value) < allWhole)) return value;
    const double whole = static_cast<double>(static_cast<std::int64_t>(value));
    return whole == 0.0 && IsNegative(value) ? -0.0 : whole;
}

FV_SCRIPT_HD inline double Floor(double value) {
    const double whole = Whole(value);
    return whole > value ? whole - 1.0 : whole;
}

FV_SCRIPT_HD inline double Ceil(double value) { return -Floor(-value); }

// Halves away from zero.
FV_SCRIPT_HD inline float Round(float value) {
    const double wide = static_cast<double>(value);
    const double whole = Whole(wide);
    if (Magnitude(wide - whole) < 0.5) return static_cast<float>(whole);
    return static_cast<float>(wide < 0.0 ? whole - 1.0 : whole + 1.0);
}

FV_SCRIPT_HD inline double PowerOfTwo(int exponent) {
    return DoubleOf(static_cast<std::uint64_t>(exponent + 1023) << 52u);
}

// The remainder of a division that truncates, exactly.
FV_SCRIPT_HD inline double Remainder(double value, double divider) {
    double rest = Magnitude(value);
    const double by = Magnitude(divider);
    if (IsNaN(value) || IsNaN(divider) || !IsFinite(value) || by == 0.0) {
        return NotANumber();
    }
    if (IsFinite(divider)) {
        while (rest >= by) {
            double step = by;
            const int apart = static_cast<int>(BitsOf(rest) >> 52u) -
                              static_cast<int>(BitsOf(by) >> 52u);
            if (apart > 1) {
                // Close to the largest multiple by a power of two.
                int left = apart - 1;
                while (left > 0) {
                    const int now = left > 1000 ? 1000 : left;
                    step *= PowerOfTwo(now);
                    left -= now;
                }
            }
            if (step + step <= rest) step += step;
            rest -= step;
        }
    }
    return IsNegative(value) ? -rest : rest;
}

inline constexpr double Pi = 3.141592653589793238462643;
inline constexpr double HalfPi = 1.570796326794896619231322;

namespace detail {

struct Angle {
    double value = 0.0;
    std::uint32_t quadrant = 0u;
};

FV_SCRIPT_HD inline std::uint32_t TwoOverPiWord(std::uint32_t index) {
    switch (index) {  // after the binary point, the highest first
    case 0u: return 0xa2f9836eu;
    case 1u: return 0x4e441529u;
    case 2u: return 0xfc2757d1u;
    case 3u: return 0xf534ddc0u;
    case 4u: return 0xdb629599u;
    case 5u: return 0x3c439041u;
    case 6u: return 0xfe5163abu;
    default: return 0u;
    }
}

// For a float: a turn in quarters and what is left, in -pi/4 to pi/4.
FV_SCRIPT_HD inline Angle Reduce(float input) {
    const double value = static_cast<double>(input);
    if (Magnitude(value) <= 1000000.0) {
        constexpr double twoOverPi = 0.6366197723675813430755351;
        constexpr double high = 1.57079632673412561417e+00;
        constexpr double low = 6.07710050650619224932e-11;
        const double scaled = value * twoOverPi;
        const std::int64_t nearest = static_cast<std::int64_t>(
                scaled >= 0.0 ? scaled + 0.5 : scaled - 0.5);
        const double count = static_cast<double>(nearest);
        return {(value - count * high) - count * low,
                static_cast<std::uint32_t>(nearest) & 3u};
    }
    const std::uint32_t bits = BitsOf(input);
    const int exponent = static_cast<int>((bits >> 23u) & 0xffu) - 150;
    const std::uint64_t digits = (bits & 0x7fffffu) | 0x800000u;
    // digits * 2^exponent * 2/pi; whole turns in front of `first` do not
    // matter, 96 bits behind the point do.
    std::uint32_t product[8] = {};
    std::uint64_t carry = 0u;
    for (std::uint32_t index = 7u; index > 0u; --index) {
        const std::uint64_t part =
                digits * TwoOverPiWord(index - 1u) + carry;
        product[index] = static_cast<std::uint32_t>(part);
        carry = part >> 32u;
    }
    product[0] = static_cast<std::uint32_t>(carry);
    // Bit 0 of the turns is `exponent` bits behind the end of product[0].
    const auto window = [&](int from) {
        std::uint32_t result = 0u;
        for (int bit = 0; bit < 32; ++bit) {
            const int at = from + bit;
            const std::uint32_t set =
                    at < 0 || at >= 256
                            ? 0u
                            : (product[at / 32] >> (31 - at % 32)) & 1u;
            result = result << 1u | set;
        }
        return result;
    };
    const int point = 32 + exponent;
    std::uint32_t turns = window(point - 32) & 3u;
    const std::uint32_t first = window(point);
    double fraction = static_cast<double>(first) * PowerOfTwo(-32) +
                      static_cast<double>(window(point + 32)) *
                              PowerOfTwo(-64) +
                      static_cast<double>(window(point + 64)) *
                              PowerOfTwo(-96);
    if (first >= 0x80000000u) {
        // 1 - fraction without losing digits: the bits' complement.
        fraction = -(static_cast<double>(~first) * PowerOfTwo(-32) +
                     static_cast<double>(~window(point + 32)) *
                             PowerOfTwo(-64) +
                     static_cast<double>(~window(point + 64)) *
                             PowerOfTwo(-96));
        turns = (turns + 1u) & 3u;
    }
    if (input < 0.0f) {
        fraction = -fraction;
        turns = (0u - turns) & 3u;
    }
    return {fraction * HalfPi, turns};
}

FV_SCRIPT_HD inline double SinNearZero(double value) {
    const double square = value * value;
    double sum = -1.0 / 121645100408832000.0;
    sum = 1.0 / 355687428096000.0 + square * sum;
    sum = -1.0 / 1307674368000.0 + square * sum;
    sum = 1.0 / 6227020800.0 + square * sum;
    sum = -1.0 / 39916800.0 + square * sum;
    sum = 1.0 / 362880.0 + square * sum;
    sum = -1.0 / 5040.0 + square * sum;
    sum = 1.0 / 120.0 + square * sum;
    sum = -1.0 / 6.0 + square * sum;
    return value + value * square * sum;
}

FV_SCRIPT_HD inline double CosNearZero(double value) {
    const double square = value * value;
    double sum = -1.0 / 6402373705728000.0;
    sum = 1.0 / 20922789888000.0 + square * sum;
    sum = -1.0 / 87178291200.0 + square * sum;
    sum = 1.0 / 479001600.0 + square * sum;
    sum = -1.0 / 3628800.0 + square * sum;
    sum = 1.0 / 40320.0 + square * sum;
    sum = -1.0 / 720.0 + square * sum;
    sum = 1.0 / 24.0 + square * sum;
    sum = -0.5 + square * sum;
    return 1.0 + square * sum;
}

}  // namespace detail

FV_SCRIPT_HD inline double SinWide(float value) {
    if (!IsFinite(static_cast<double>(value))) return NotANumber();
    const detail::Angle angle = detail::Reduce(value);
    const double result = (angle.quadrant & 1u) != 0u
                                  ? detail::CosNearZero(angle.value)
                                  : detail::SinNearZero(angle.value);
    return (angle.quadrant & 2u) != 0u ? -result : result;
}

FV_SCRIPT_HD inline double CosWide(float value) {
    if (!IsFinite(static_cast<double>(value))) return NotANumber();
    const detail::Angle angle = detail::Reduce(value);
    const double result = (angle.quadrant & 1u) != 0u
                                  ? detail::SinNearZero(angle.value)
                                  : detail::CosNearZero(angle.value);
    return ((angle.quadrant + 1u) & 2u) != 0u ? -result : result;
}

FV_SCRIPT_HD inline float Sin(float value) {
    return static_cast<float>(SinWide(value));
}

FV_SCRIPT_HD inline float Cos(float value) {
    return static_cast<float>(CosWide(value));
}

FV_SCRIPT_HD inline float Tan(float value) {
    return static_cast<float>(SinWide(value) / CosWide(value));
}

// For 0 to 1.
FV_SCRIPT_HD inline double AtanUnit(double value) {
    double small = value;
    for (int half = 0; half < 2; ++half) {
        small = small / (1.0 + sqrt(1.0 + small * small));
    }
    const double square = small * small;
    double sum = 0.0;
    for (int odd = 25; odd >= 3; odd -= 2) {
        sum = square * ((((odd - 1) / 2) % 2 == 0 ? 1.0 : -1.0) /
                                static_cast<double>(odd) +
                        sum);
    }
    return 4.0 * (small + small * sum);
}

FV_SCRIPT_HD inline double Atan2Wide(double y, double x) {
    if (IsNaN(y) || IsNaN(x)) return NotANumber();
    const double up = Magnitude(y);
    const double right = Magnitude(x);
    double angle = 0.0;
    if (up == 0.0) {
        angle = 0.0;
    } else if (right == 0.0) {
        angle = HalfPi;
    } else if (!IsFinite(up) && !IsFinite(right)) {
        angle = HalfPi / 2.0;
    } else if (up <= right) {
        angle = AtanUnit(up / right);
    } else {
        angle = HalfPi - AtanUnit(right / up);
    }
    if (IsNegative(x)) angle = Pi - angle;
    return IsNegative(y) ? -angle : angle;
}

FV_SCRIPT_HD inline float Atan2(float y, float x) {
    return static_cast<float>(
            Atan2Wide(static_cast<double>(y), static_cast<double>(x)));
}

FV_SCRIPT_HD inline float Atan(float value) {
    return static_cast<float>(Atan2Wide(static_cast<double>(value), 1.0));
}

FV_SCRIPT_HD inline float Asin(float value) {
    const double wide = static_cast<double>(value);
    if (!(wide >= -1.0 && wide <= 1.0)) {
        return static_cast<float>(NotANumber());
    }
    return static_cast<float>(
            Atan2Wide(wide, sqrt((1.0 - wide) * (1.0 + wide))));
}

// The game's own, for the functions of the game that scripts call: its library
// works on the x87 stack, where every step is rounded to 24 bits. The mod's
// library is newer and works in 53 bits.
FV_SCRIPT_HD inline float GameAsin(float value) {
    if (!(value >= -1.0f && value <= 1.0f)) {
        return static_cast<float>(NotANumber());
    }
    const float above = 1.0f + value;
    const float below = 1.0f - value;
    const float square = above * below;
    const float side = static_cast<float>(sqrt(static_cast<double>(square)));
    return static_cast<float>(Atan2Wide(static_cast<double>(value),
                                        static_cast<double>(side)));
}

FV_SCRIPT_HD inline float Acos(float value) {
    const double wide = static_cast<double>(value);
    if (!(wide >= -1.0 && wide <= 1.0)) {
        return static_cast<float>(NotANumber());
    }
    return static_cast<float>(
            Atan2Wide(sqrt((1.0 - wide) * (1.0 + wide)), wide));
}

FV_SCRIPT_HD inline float Sqrt(float value) {
    if (value < 0.0f) return static_cast<float>(NotANumber());
    return static_cast<float>(sqrt(static_cast<double>(value)));
}

inline constexpr double Ln2High = 6.93147180369123816490e-01;
inline constexpr double Ln2Low = 1.90821492927058770002e-10;

FV_SCRIPT_HD inline double ExpWide(double value) {
    if (IsNaN(value)) return value;
    if (value > 709.0) return Infinity();
    if (value < -745.0) return 0.0;
    constexpr double oneOverLn2 = 1.442695040888963407359925;
    const double scaled = value * oneOverLn2;
    const int count =
            static_cast<int>(scaled >= 0.0 ? scaled + 0.5 : scaled - 0.5);
    const double rest = (value - static_cast<double>(count) * Ln2High) -
                        static_cast<double>(count) * Ln2Low;
    double sum = 1.0;
    for (int term = 17; term >= 1; --term) {
        sum = 1.0 + rest * sum / static_cast<double>(term);
    }
    const int half = count / 2;
    return sum * PowerOfTwo(half) * PowerOfTwo(count - half);
}

FV_SCRIPT_HD inline double LogWide(double value) {
    if (IsNaN(value) || value < 0.0) return NotANumber();
    if (value == 0.0) return -Infinity();
    if (!IsFinite(value)) return value;
    const std::uint64_t bits = BitsOf(value);  // a float is never denormal here
    int exponent = static_cast<int>(bits >> 52u) - 1023;
    double part = DoubleOf((bits & 0x000fffffffffffffu) |
                           0x3ff0000000000000u);
    if (part > 1.41421356237309504880) {
        part *= 0.5;
        ++exponent;
    }
    const double ratio = (part - 1.0) / (part + 1.0);
    const double square = ratio * ratio;
    double sum = 0.0;
    for (int odd = 25; odd >= 3; odd -= 2) {
        sum = square * (1.0 / static_cast<double>(odd) + sum);
    }
    const double count = static_cast<double>(exponent);
    return count * Ln2High +
           (2.0 * ratio + (2.0 * ratio * sum + count * Ln2Low));
}

FV_SCRIPT_HD inline float Exp(float value) {
    return static_cast<float>(ExpWide(static_cast<double>(value)));
}

FV_SCRIPT_HD inline float Log(float value) {
    return static_cast<float>(LogWide(static_cast<double>(value)));
}

FV_SCRIPT_HD inline float Log2(float value) {
    return static_cast<float>(LogWide(static_cast<double>(value)) /
                              0.693147180559945309417232);
}

FV_SCRIPT_HD inline float Log10(float value) {
    return static_cast<float>(LogWide(static_cast<double>(value)) /
                              2.302585092994045684017991);
}

FV_SCRIPT_HD inline double PowWide(double base, double power) {
    if (power == 0.0 || base == 1.0) return 1.0;
    if (IsNaN(base) || IsNaN(power)) return NotANumber();
    const double size = Magnitude(base);
    const bool whole = Whole(power) == power;
    const bool odd = whole && Magnitude(power) < 9007199254740992.0 &&
                     Remainder(power, 2.0) != 0.0;
    if (!IsFinite(power)) {
        if (size == 1.0) return 1.0;
        return (size > 1.0) == (power > 0.0) ? Infinity() : 0.0;
    }
    if (size == 0.0 || !IsFinite(size)) {
        const double result =
                (size == 0.0) == (power > 0.0) ? 0.0 : Infinity();
        return odd && IsNegative(base) ? -result : result;
    }
    if (base < 0.0 && !whole) return NotANumber();
    double result = 1.0;
    if (whole && Magnitude(power) <= 64.0) {
        // Exact as long as a double holds it.
        double square = size;
        for (int left = static_cast<int>(Magnitude(power)); left != 0;
             left >>= 1) {
            if ((left & 1) != 0) result *= square;
            square *= square;
        }
        if (power < 0.0) result = 1.0 / result;
    } else {
        result = ExpWide(power * LogWide(size));
    }
    return odd && base < 0.0 ? -result : result;
}

FV_SCRIPT_HD inline float Pow(float base, float power) {
    return static_cast<float>(PowWide(static_cast<double>(base),
                                      static_cast<double>(power)));
}

}  // namespace forevervalidator::scripts::math

#endif
