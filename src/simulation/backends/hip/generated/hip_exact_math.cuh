// Generated from src/simulation/backends/cuda/cuda_exact_math.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#ifndef FOREVERVALIDATOR_HIP_EXACT_MATH_CUH
#define FOREVERVALIDATOR_HIP_EXACT_MATH_CUH

#if !defined(FOREVERVALIDATOR_HIP_CODE_ON_PROCESSOR)
#include <hip/hip_runtime.h>
#endif

#include <cstdint>

// Switches of the car's step on graphics cards, each on unless it is defined as
// 0. None of them changes a result.
//
// sines and cosines in pairs of floats instead of binary64
#ifndef FOREVERVALIDATOR_GPU_PAIR_TRIGONOMETRY
#define FOREVERVALIDATOR_GPU_PAIR_TRIGONOMETRY 1
#endif
// long ways that are almost never taken stand out of line
#ifndef FOREVERVALIDATOR_GPU_RARE_OUT_OF_LINE
#define FOREVERVALIDATOR_GPU_RARE_OUT_OF_LINE 1
#endif
// searches leave out what only a view of the car shows
#ifndef FOREVERVALIDATOR_GPU_SEARCH_UNSEEN
#define FOREVERVALIDATOR_GPU_SEARCH_UNSEEN 1
#endif
// a curve is looked up from the keys of the time before
#ifndef FOREVERVALIDATOR_GPU_KEPT_CURVES
#define FOREVERVALIDATOR_GPU_KEPT_CURVES 1
#endif
// the body's place, speeds and forces are in registers while the forces and
// the contacts are worked through
#ifndef FOREVERVALIDATOR_GPU_BODY_IN_REGISTERS
#define FOREVERVALIDATOR_GPU_BODY_IN_REGISTERS 1
#endif
// what is the same for all wheels, contacts or substeps is worked out once
#ifndef FOREVERVALIDATOR_GPU_WORK_ONCE
#define FOREVERVALIDATOR_GPU_WORK_ONCE 1
#endif

#if FOREVERVALIDATOR_GPU_RARE_OUT_OF_LINE
#define FOREVERVALIDATOR_GPU_RARE __noinline__
#else
#define FOREVERVALIDATOR_GPU_RARE inline
#endif

namespace forevervalidator::simulation::hip::exact {
namespace detail {

constexpr double Pi = 3.14159265358979323846264338327950288;
constexpr double HalfPi = 1.57079632679489661923132169163975144;
constexpr double QuarterPi = 0.785398163397448309615660845819875721;
constexpr double TwoOverPi = 0.636619772367581343075535053490057448;
constexpr double HalfPiHigh = 1.570796326734125614166;
constexpr double HalfPiLow = 6.07710050650619224932e-11;
constexpr double Log2E = 1.44269504088896340735992468100189214;
constexpr double Ln2High = 0.693147180559945286227;
constexpr double Ln2Low = 2.31904681384629955842e-17;

__device__ inline float QuietNaN(bool negative = false) {
    return __uint_as_float((negative ? 0x80000000u : 0u) | 0x7fc00000u);
}

__device__ inline double PowerOfTwo(int exponent) {
    if (exponent < -1022) {
        return 0.0;
    }
    if (exponent > 1023) {
        return __longlong_as_double(0x7ff0000000000000ull);
    }
    return ldexp(1.0, exponent);
}

__device__ inline double AtanUnit(double value) {
    const bool aroundOne = value > 0.4142135623730950488;
    const double reduced =
            aroundOne ? (value - 1.0) / (value + 1.0) : value;
    const double square = reduced * reduced;
    double power = reduced;
    double result = reduced;
    // (a rare way: 24 divisions one after another would be 7 KB of code at every place, and the cards' instruction caches are full)
#pragma unroll(1)
    for (unsigned termIndex = 1u; termIndex <= 24u; ++termIndex) {
        power *= -square;
        result += power / static_cast<double>(termIndex * 2u + 1u);
    }
    return aroundOne ? QuarterPi + result : result;
}

__device__ inline double Atan2(double y, double x) {
    const bool yNegative = signbit(y);
    const bool xNegative = signbit(x);
    const double absY = fabs(y);
    const double absX = fabs(x);
    if (absY == 0.0) {
        if (xNegative) {
            return yNegative ? -Pi : Pi;
        }
        return y;
    }
    if (absX == 0.0) {
        return yNegative ? -HalfPi : HalfPi;
    }
    double angle = absY <= absX
            ? AtanUnit(absY / absX)
            : HalfPi - AtanUnit(absX / absY);
    if (xNegative) {
        angle = Pi - angle;
    }
    return yNegative ? -angle : angle;
}

struct AtanApproximation {
    double value;
    double error;
};

__device__ inline AtanApproximation AtanUnitApproximation(
        double value) {
    const bool aroundOne = value > 0.4142135623730950488;
    const double reduced =
            aroundOne ? (value - 1.0) / (value + 1.0) : value;
    const double square = reduced * reduced;
    double power = reduced;
    double result = reduced;
    for (unsigned termIndex = 1u; termIndex <= 8u; ++termIndex) {
        power *= -square;
        result += power / static_cast<double>(termIndex * 2u + 1u);
    }
    const double firstOmitted = power * -square;
    const double tailBound =
            fabs(firstOmitted) /
            (19.0 * (1.0 - square));
    return {
            aroundOne ? QuarterPi + result : result,
            tailBound + 2.0e-14,
    };
}

__device__ inline AtanApproximation Atan2Approximation(
        double y, double x) {
    const bool yNegative = signbit(y);
    const bool xNegative = signbit(x);
    const double absY = fabs(y);
    const double absX = fabs(x);
    AtanApproximation result =
            absY <= absX
            ? AtanUnitApproximation(absY / absX)
            : AtanUnitApproximation(absX / absY);
    if (absY > absX) {
        result.value = HalfPi - result.value;
    }
    if (xNegative) {
        result.value = Pi - result.value;
    }
    if (yNegative) {
        result.value = -result.value;
    }
    return result;
}

__device__ inline bool CertifiedFloatRound(
        const AtanApproximation &approximation,
        float *result) {
    const float rounded = __double2float_rn(
            approximation.value);
    const float previous = nextafterf(
            rounded,
            -__uint_as_float(0x7f800000u));
    const float next = nextafterf(
            rounded,
            __uint_as_float(0x7f800000u));
    const double lower =
            (static_cast<double>(previous) +
             static_cast<double>(rounded)) *
            0.5;
    const double upper =
            (static_cast<double>(rounded) +
             static_cast<double>(next)) *
            0.5;
    if (approximation.value - approximation.error <= lower ||
        approximation.value + approximation.error >= upper) {
        return false;
    }
    *result = rounded;
    return true;
}

__device__ inline double SinPolynomial(double value) {
    const double square = value * value;
    double coefficient = -1.0 / 121645100408832000.0;
    coefficient = 1.0 / 355687428096000.0 + square * coefficient;
    coefficient = -1.0 / 1307674368000.0 + square * coefficient;
    coefficient = 1.0 / 6227020800.0 + square * coefficient;
    coefficient = -1.0 / 39916800.0 + square * coefficient;
    coefficient = 1.0 / 362880.0 + square * coefficient;
    coefficient = -1.0 / 5040.0 + square * coefficient;
    coefficient = 1.0 / 120.0 + square * coefficient;
    coefficient = -1.0 / 6.0 + square * coefficient;
    return value + value * square * coefficient;
}

__device__ inline double CosPolynomial(double value) {
    const double square = value * value;
    double coefficient = -1.0 / 6402373705728000.0;
    coefficient = 1.0 / 20922789888000.0 + square * coefficient;
    coefficient = -1.0 / 87178291200.0 + square * coefficient;
    coefficient = 1.0 / 479001600.0 + square * coefficient;
    coefficient = -1.0 / 3628800.0 + square * coefficient;
    coefficient = 1.0 / 40320.0 + square * coefficient;
    coefficient = -1.0 / 720.0 + square * coefficient;
    coefficient = 1.0 / 24.0 + square * coefficient;
    coefficient = -0.5 + square * coefficient;
    return 1.0 + square * coefficient;
}

struct ReducedAngle {
    double value;
    unsigned quadrant;
};

struct FixedProduct {
    std::uint64_t limbs[4];
};

__device__ inline FixedProduct MultiplyTwoOverPi(
        std::uint32_t significand) {
    constexpr std::uint64_t fixed[3] = {
            0xdb6295993c439041ull,
            0xfc2757d1f534ddc0ull,
            0xa2f9836e4e441529ull,
    };
    FixedProduct result{};
    std::uint64_t carry = 0u;
    for (unsigned index = 0u; index < 3u; ++index) {
        const std::uint64_t limb = fixed[index];
        const std::uint64_t low =
                static_cast<std::uint64_t>(
                        static_cast<std::uint32_t>(limb)) *
                        significand +
                carry;
        const std::uint64_t high =
                static_cast<std::uint64_t>(
                        static_cast<std::uint32_t>(limb >> 32u)) *
                        significand +
                (low >> 32u);
        result.limbs[index] =
                (low & 0xffffffffu) | (high << 32u);
        carry = high >> 32u;
    }
    result.limbs[3] = carry;
    return result;
}

__device__ inline bool FixedBit(const FixedProduct &value,
                                unsigned bitIndex) {
    return bitIndex < 256u &&
           ((value.limbs[bitIndex / 64u] >>
             (bitIndex % 64u)) &
            1u) != 0u;
}

__device__ inline bool AnyFixedBitsBelow(
        const FixedProduct &value,
        unsigned bitCount) {
    const unsigned fullLimbs = bitCount / 64u;
    for (unsigned index = 0u;
         index < fullLimbs && index < 4u;
         ++index) {
        if (value.limbs[index] != 0u) {
            return true;
        }
    }
    const unsigned remaining = bitCount % 64u;
    return fullLimbs < 4u && remaining != 0u &&
           (value.limbs[fullLimbs] &
            ((std::uint64_t{1} << remaining) - 1u)) != 0u;
}

__device__ inline ReducedAngle ReduceLargeAngle(float input) {
    int binaryExponent = 0;
    const float mantissa = frexpf(fabsf(input), &binaryExponent);
    const int exponent = binaryExponent - 1;
    const std::uint32_t significand =
            static_cast<std::uint32_t>(
                    ldexp(static_cast<double>(mantissa), 24));
    const FixedProduct product = MultiplyTwoOverPi(significand);
    const unsigned binaryPoint =
            static_cast<unsigned>(215 - exponent);
    unsigned nearest =
            (FixedBit(product, binaryPoint) ? 1u : 0u) |
            (FixedBit(product, binaryPoint + 1u) ? 2u : 0u);
    const bool halfway = FixedBit(product, binaryPoint - 1u);
    const bool below = AnyFixedBitsBelow(product, binaryPoint - 1u);
    const bool roundUp = halfway && (below || (nearest & 1u) != 0u);
    if (roundUp) {
        nearest = (nearest + 1u) & 3u;
    }
    double fraction = 0.0;
    double weight = 0.5;
    for (unsigned offset = 1u; offset <= 64u; ++offset) {
        if (FixedBit(product, binaryPoint - offset)) {
            fraction += weight;
        }
        weight *= 0.5;
    }
    if (roundUp) {
        fraction -= 1.0;
    }
    if (signbit(input)) {
        fraction = -fraction;
        nearest = (0u - nearest) & 3u;
    }
    return {fraction * HalfPi, nearest};
}

__device__ inline ReducedAngle ReduceAngle(float input) {
    if (fabsf(input) > 1000000.0f) {
        return ReduceLargeAngle(input);
    }
    const double value = static_cast<double>(input);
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

}  // namespace detail

// The same functions in pairs of binary32 values, for the angles and ratios
// that a car has. Most graphics cards for players work out binary64 at a 32nd
// (some at a 64th) of the speed of binary32. A pair holds about 40 bits here;
// where they do not settle the rounding (about one value in ten thousand) the
// binary64 way decides. For Sin, Cos, SinCos and Asin every binary32
// input was compared with the binary64 way: tests/hip_exact_math_pair_tests.cpp.
namespace pair {

struct Pair {
    float high;
    float low;
};

// left + right, exactly, for |left| >= |right| or left == 0.
__device__ __forceinline__ Pair SumOrdered(float left, float right) {
    const float sum = left + right;
    return {sum, right - (sum - left)};
}

__device__ __forceinline__ Pair Sum(float left, float right) {
    const float sum = left + right;
    const float taken = sum - left;
    return {sum, (left - (sum - taken)) + (right - taken)};
}

__device__ __forceinline__ Pair Product(float left, float right) {
    const float product = left * right;
    return {product, fmaf(left, right, -product)};
}

__device__ __forceinline__ Pair Product(const Pair &left, const Pair &right) {
    const float product = left.high * right.high;
    return {product,
            fmaf(left.high, right.low,
                 fmaf(left.low, right.high,
                      fmaf(left.high, right.high, -product)))};
}

// The value rounded to binary32, if an error of 2^-34 of it leaves no doubt.
__device__ __forceinline__ bool Round(const Pair &value, float *result) {
    const float doubt = value.high * 5.8207661e-11f;
    const float first = value.high + (value.low - doubt);
    const float second = value.high + (value.low + doubt);
    *result = first;
    return first == second;
}

// angle = quarters * pi/2 + the pair. Not for angles beyond LargestAngle nor
// for those next to a multiple of pi/2 (but 0). Every float was tried: up to 32
// all sines, cosines and arcsines are those of the binary64 way (of the angles
// from there to 64, +-49.4946 is not).
constexpr float LargestAngle = 32.0f;
constexpr float NextToQuarter = 0.00390625f;

__device__ __forceinline__ bool Reduce(
        float angle, Pair *reduced, unsigned *quarters) {
#if !FOREVERVALIDATOR_GPU_PAIR_TRIGONOMETRY
    return false;
#endif
    if (!(fabsf(angle) <= LargestAngle)) return false;
    const float count = rintf(angle * 0.63661977f);
    const float high = fmaf(count, -1.5707963705062866f, angle);
    *quarters = static_cast<unsigned>(static_cast<int>(count)) & 3u;
    *reduced = SumOrdered(high, count * 4.371138828673793e-08f);
    return count == 0.0f || fabsf(high) >= NextToQuarter;
}

__device__ __forceinline__ Pair Square(const Pair &value) {
    const float square = value.high * value.high;
    return {square,
            fmaf(value.high + value.high, value.low,
                 fmaf(value.high, value.high, -square))};
}

// first + square * (second + square * rest), first and second as pairs
__device__ __forceinline__ Pair Series(
        const Pair &square, const Pair &first, const Pair &second,
        float rest) {
    Pair inner = SumOrdered(second.high, square.high * rest);
    inner.low += second.low;
    const Pair product = Product(square, inner);
    Pair outer = SumOrdered(first.high, product.high);
    outer.low += product.low + first.low;
    return outer;
}

__device__ __forceinline__ Pair Sine(const Pair &angle, const Pair &square) {
    float rest = 1.6059044372074283e-10f;
    rest = fmaf(square.high, rest, -2.5052107943679403e-08f);
    rest = fmaf(square.high, rest, 2.7557318844628753e-06f);
    rest = fmaf(square.high, rest, -0.00019841270113829523f);
    const Pair factor = Product(
            square,
            Series(square,
                   {-0.1666666716337204f, 4.967053879312289e-09f},
                   {0.008333333767950535f, -4.34617203337595e-10f}, rest));
    const Pair change = Product(angle, factor);
    Pair result = SumOrdered(angle.high, change.high);
    result.low += change.low + angle.low;
    return result;
}

__device__ __forceinline__ Pair Cosine(const Pair &square) {
    float rest = -1.147074536050896e-11f;
    rest = fmaf(square.high, rest, 2.0876755879584152e-09f);
    rest = fmaf(square.high, rest, -2.755731998149713e-07f);
    rest = fmaf(square.high, rest, 2.4801587642286904e-05f);
    rest = fmaf(square.high, rest, -0.0013888889225199819f);
    const Pair change = Product(
            square,
            Series(square, {-0.5f, 0.0f},
                   {0.0416666679084301f, -1.2417634698280722e-09f}, rest));
    Pair result = SumOrdered(1.0f, change.high);
    result.low += change.low;
    return result;
}

// The angle whose tangent is y / x, for x > 0 and y > 0 of which none is next
// to 0 or next to infinity against the other.
__device__ __forceinline__ bool ArctangentPair(float y, float x, Pair *result) {
#if !FOREVERVALIDATOR_GPU_PAIR_TRIGONOMETRY
    return false;
#endif
    const float absoluteY = y;
    const bool steep = absoluteY > x;
    const float small = steep ? x : absoluteY;
    const float large = steep ? absoluteY : x;
    if (!(small >= 1.0e-10f && large <= 4.0f)) return false;
    // The angle whose tangent is the nearest quarter, and what is left.
    float tangent = 0.0f;
    Pair known{0.0f, 0.0f};
    if (small > large * 0.125f) {
        tangent = 0.25f;
        known = {0.244978666305542f, -3.1786777654474463e-09f};
    }
    if (small > large * 0.375f) {
        tangent = 0.5f;
        known = {0.46364760398864746f, 5.01215868808913e-09f};
    }
    if (small > large * 0.625f) {
        tangent = 0.75f;
        known = {0.6435011029243469f, 5.868937336117597e-09f};
    }
    if (small > large * 0.875f) {
        tangent = 1.0f;
        known = {0.7853981852531433f, -2.1855694143368964e-08f};
    }
    const Pair taken = Product(tangent, large);
    Pair above = Sum(small, -taken.high);
    above.low -= taken.low;
    const Pair added = Product(tangent, small);
    Pair below = SumOrdered(large, added.high);
    below.low += added.low;
    const float inverse = 1.0f / below.high;
    const float quotient = above.high * inverse;
    const Pair left{
            quotient,
            (fmaf(-quotient, below.high, above.high) +
             fmaf(-quotient, below.low, above.low)) *
                    inverse};
    const Pair square = Square(left);
    float rest = 0.07692307692307693f;
    rest = fmaf(square.high, rest, -0.09090909090909091f);
    rest = fmaf(square.high, rest, 0.1111111111111111f);
    rest = fmaf(square.high, rest, -0.14285714285714285f);
    rest = fmaf(square.high, rest, 0.2f);
    Pair factor = SumOrdered(-0.3333333432674408f, square.high * rest);
    factor.low += 9.934107758624577e-09f;
    const Pair change = Product(left, Product(square, factor));
    Pair angle = SumOrdered(left.high, change.high);
    angle.low += change.low + left.low;
    Pair sum = SumOrdered(known.high, angle.high);
    sum.low += angle.low + known.low;
    if (steep) {
        const Pair rest90 = SumOrdered(1.5707963705062866f, -sum.high);
        sum = {rest90.high,
               rest90.low + (-4.371138828673793e-08f - sum.low)};
    }
    *result = sum;
    return true;
}

// atan2(y, x) for x > 0.
__device__ __forceinline__ bool Arctangent(float y, float x, float *result) {
    Pair angle;
    if (!ArctangentPair(fabsf(y), x, &angle) || !Round(angle, result)) return false;
    *result = copysignf(*result, y);
    return true;
}

// atan2(y, x) for all y and x that are not next to 0 against each other. Both
// are taken times a power of two that brings the greater one to 1 to 2: no
// rounding. The angle on the other side is as far from pi, which only makes the
// error less of it.
__device__ __forceinline__ bool ArctangentAround(float y, float x, float *result) {
    const float absoluteY = fabsf(y), absoluteX = fabsf(x);
    const float large = absoluteY > absoluteX ? absoluteY : absoluteX;
    if (!(large >= 1.0e-18f && large <= 1.0e18f)) return false;
    const float scale = __uint_as_float(0x7f000000u - (__float_as_uint(large) & 0x7f800000u));
    Pair angle;
    if (!ArctangentPair(absoluteY * scale, absoluteX * scale, &angle)) return false;
    if (signbit(x)) {
        const Pair rest = SumOrdered(3.1415927410125732f, -angle.high);
        angle = {rest.high, rest.low + (-8.742277657347586e-08f - angle.low)};
    }
    if (!Round(angle, result)) return false;
    *result = copysignf(*result, y);
    return true;
}

}  // namespace pair

__device__ inline float FromDouble(double value) {
    if (isnan(value)) {
        return detail::QuietNaN(signbit(value));
    }
    return __double2float_rn(value);
}

__device__ inline float FromUnsignedInteger(std::uint32_t value) {
    return __uint2float_rn(value);
}

__device__ inline float Divide(float numerator, float denominator) {
    return numerator / denominator;
}

// fmod(trunc(|value|), 2^32), with the sign; 0 from 2^64 on
__device__ inline std::uint32_t TruncateToUint32Modulo(float value) {
    const std::uint32_t bits = __float_as_uint(value);
    const std::uint32_t exponent = (bits >> 23u) & 0xffu;
    if (exponent < 127u || exponent >= 127u + 64u) {
        return 0u;
    }
    const std::uint32_t significand = (bits & 0x7fffffu) | 0x800000u;
    const std::uint32_t magnitude = exponent <= 150u
            ? significand >> (150u - exponent)
            : (exponent < 150u + 32u ? significand << (exponent - 150u) : 0u);
    return (bits >> 31u) != 0u ? 0u - magnitude : magnitude;
}

namespace detail {

template <typename = void>
__device__ FOREVERVALIDATOR_GPU_RARE float SqrtWide(float value) {
    return FromDouble(sqrt(static_cast<double>(value)));
}

template <typename = void>
__device__ FOREVERVALIDATOR_GPU_RARE float DivideWide(float left, float right) {
    return FromDouble(static_cast<double>(left) /
                      static_cast<double>(right));
}

}  // namespace detail

__device__ inline float Sqrt(float value) {
    if (value >= 0.0f) {
        return sqrtf(value);
    }
    return detail::SqrtWide<>(value);
}

// left / right in binary64, rounded to binary32. That is the binary32 quotient:
// a quotient of two binary32 values that is not halfway between two binary32
// values is farther than 2^-50 of itself from there, also where the result is
// subnormal. (The binary64 way stays for the sign of a NaN.)
__device__ inline float DivideRounded(float left, float right) {
    const float quotient = left / right;
    if (isnan(quotient)) {
        return detail::DivideWide<>(left, right);
    }
    return quotient;
}


namespace detail {

// (in binary64 alone)
template <typename = void>
__device__ FOREVERVALIDATOR_GPU_RARE float Atan2Wide(float y, float x) {
    if (isnan(x) || isnan(y)) {
        return QuietNaN();
    }
    if (y != 0.0f && x != 0.0f &&
        isfinite(y) && isfinite(x)) {
        const AtanApproximation approximation =
                Atan2Approximation(
                        static_cast<double>(y),
                        static_cast<double>(x));
        float result = 0.0f;
        if (CertifiedFloatRound(
                    approximation, &result)) {
            return result;
        }
    }
    return FromDouble(Atan2(
            static_cast<double>(y), static_cast<double>(x)));
}

}  // namespace detail

__device__ inline float Atan2(float y, float x) {
    float quick;
    if (y != 0.0f && x != 0.0f && pair::ArctangentAround(y, x, &quick)) return quick;
    return detail::Atan2Wide<>(y, x);
}

// (Acos and Exp: only for the burnout in a circle)
namespace detail {

template <typename = void>
__device__ FOREVERVALIDATOR_GPU_RARE float AcosWide(float value) {
    if (isnan(value) || value < -1.0f || value > 1.0f) {
        return detail::QuietNaN();
    }
    const float positive = 1.0f + value;
    const float negative = 1.0f - value;
    return Atan2(Sqrt(positive * negative), value);
}

}  // namespace detail

__device__ inline float Acos(float value) {
    return detail::AcosWide<>(value);
}

namespace detail {

template <typename = void>
__device__ FOREVERVALIDATOR_GPU_RARE float AsinWide(float value) {
    if (isnan(value) || value < -1.0f || value > 1.0f) {
        return detail::QuietNaN();
    }
    const float positive = 1.0f + value;
    const float negative = 1.0f - value;
    return Atan2Wide<>(value, Sqrt(positive * negative));
}

}  // namespace detail

__device__ inline float Asin(float value) {
    if (fabsf(value) < 1.0f) {
        float result;
        if (pair::Arctangent(
                    value, sqrtf((1.0f + value) * (1.0f - value)),
                    &result)) {
            return result;
        }
    }
    return detail::AsinWide<>(value);
}

namespace detail {

// The binary64 ways are out of line (templates so that several sources may
// hold them): almost never taken, and long.
template <typename = void>
__device__ FOREVERVALIDATOR_GPU_RARE float SinWide(float value) {
    if (!isfinite(value)) {
        return detail::QuietNaN();
    }
    const detail::ReducedAngle reduced = detail::ReduceAngle(value);
    double result = 0.0;
    switch (reduced.quadrant) {
    case 0u: result = detail::SinPolynomial(reduced.value); break;
    case 1u: result = detail::CosPolynomial(reduced.value); break;
    case 2u: result = -detail::SinPolynomial(reduced.value); break;
    default: result = -detail::CosPolynomial(reduced.value); break;
    }
    return FromDouble(result);
}

template <typename = void>
__device__ FOREVERVALIDATOR_GPU_RARE float CosWide(float value) {
    if (!isfinite(value)) {
        return detail::QuietNaN();
    }
    const detail::ReducedAngle reduced = detail::ReduceAngle(value);
    double result = 0.0;
    switch (reduced.quadrant) {
    case 0u: result = detail::CosPolynomial(reduced.value); break;
    case 1u: result = -detail::SinPolynomial(reduced.value); break;
    case 2u: result = -detail::CosPolynomial(reduced.value); break;
    default: result = detail::SinPolynomial(reduced.value); break;
    }
    return FromDouble(result);
}

}  // namespace detail

struct SinCosResult {
    float sine;
    float cosine;
};

namespace detail {

template <typename = void>
__device__ FOREVERVALIDATOR_GPU_RARE SinCosResult SinCosWide(float value) {
    if (!isfinite(value)) {
        const float nan = detail::QuietNaN();
        return {nan, nan};
    }
    const detail::ReducedAngle reduced = detail::ReduceAngle(value);
    double sine = 0.0;
    double cosine = 0.0;
    switch (reduced.quadrant) {
    case 0u:
        sine = detail::SinPolynomial(reduced.value);
        cosine = detail::CosPolynomial(reduced.value);
        break;
    case 1u:
        sine = detail::CosPolynomial(reduced.value);
        cosine = -detail::SinPolynomial(reduced.value);
        break;
    case 2u:
        sine = -detail::SinPolynomial(reduced.value);
        cosine = -detail::CosPolynomial(reduced.value);
        break;
    default:
        sine = -detail::CosPolynomial(reduced.value);
        cosine = detail::SinPolynomial(reduced.value);
        break;
    }
    return {FromDouble(sine), FromDouble(cosine)};
}

}  // namespace detail

__device__ inline float Sin(float value) {
    pair::Pair angle;
    unsigned quarters;
    if (pair::Reduce(value, &angle, &quarters)) {
        const pair::Pair square = pair::Square(angle);
        float result;
        if (pair::Round((quarters & 1u) == 0u
                                ? pair::Sine(angle, square)
                                : pair::Cosine(square),
                        &result)) {
            return (quarters & 2u) == 0u ? result : -result;
        }
    }
    return detail::SinWide<>(value);
}

__device__ inline float Cos(float value) {
    pair::Pair angle;
    unsigned quarters;
    if (pair::Reduce(value, &angle, &quarters)) {
        const pair::Pair square = pair::Square(angle);
        float result;
        if (pair::Round((quarters & 1u) == 0u
                                ? pair::Cosine(square)
                                : pair::Sine(angle, square),
                        &result)) {
            return ((quarters + 1u) & 2u) == 0u ? result : -result;
        }
    }
    return detail::CosWide<>(value);
}

__device__ inline SinCosResult SinCos(float value) {
    pair::Pair angle;
    unsigned quarters;
    if (pair::Reduce(value, &angle, &quarters)) {
        const pair::Pair square = pair::Square(angle);
        float sine;
        float cosine;
        const bool sineIsSure = pair::Round(pair::Sine(angle, square), &sine);
        if (pair::Round(pair::Cosine(square), &cosine) && sineIsSure) {
            const bool odd = (quarters & 1u) != 0u;
            const float first = odd ? cosine : sine;
            const float second = odd ? sine : cosine;
            return {(quarters & 2u) == 0u ? first : -first,
                    ((quarters + 1u) & 2u) == 0u ? second : -second};
        }
    }
    return detail::SinCosWide<>(value);
}

__device__ inline float Tan(float value) {
    if (!isfinite(value)) {
        return detail::QuietNaN();
    }
    const detail::ReducedAngle reduced = detail::ReduceAngle(value);
    const double sine = detail::SinPolynomial(reduced.value);
    const double cosine = detail::CosPolynomial(reduced.value);
    return FromDouble((reduced.quadrant & 1u) == 0u
            ? sine / cosine
            : -cosine / sine);
}

namespace detail {

template <typename = void>
__device__ FOREVERVALIDATOR_GPU_RARE float ExpWide(float value) {
    if (isnan(value)) {
        return value;
    }
    if (value > 89.0f) {
        return __uint_as_float(0x7f800000u);
    }
    if (value < -110.0f) {
        return 0.0f;
    }
    const double input = static_cast<double>(value);
    const double scaled = input * detail::Log2E;
    const int exponent = scaled >= 0.0
            ? static_cast<int>(scaled + 0.5)
            : static_cast<int>(scaled - 0.5);
    const double reduced =
            (input - static_cast<double>(exponent) * detail::Ln2High) -
            static_cast<double>(exponent) * detail::Ln2Low;
    double tail = 1.0 / 355687428096000.0;
    tail = 1.0 / 20922789888000.0 + reduced * tail;
    tail = 1.0 / 1307674368000.0 + reduced * tail;
    tail = 1.0 / 87178291200.0 + reduced * tail;
    tail = 1.0 / 6227020800.0 + reduced * tail;
    tail = 1.0 / 479001600.0 + reduced * tail;
    tail = 1.0 / 39916800.0 + reduced * tail;
    tail = 1.0 / 3628800.0 + reduced * tail;
    tail = 1.0 / 362880.0 + reduced * tail;
    tail = 1.0 / 40320.0 + reduced * tail;
    tail = 1.0 / 5040.0 + reduced * tail;
    tail = 1.0 / 720.0 + reduced * tail;
    tail = 1.0 / 120.0 + reduced * tail;
    tail = 1.0 / 24.0 + reduced * tail;
    tail = 1.0 / 6.0 + reduced * tail;
    tail = 0.5 + reduced * tail;
    const double polynomial =
            1.0 + reduced * (1.0 + reduced * tail);
    return FromDouble(polynomial * detail::PowerOfTwo(exponent));
}

}  // namespace detail

__device__ inline float Exp(float value) {
    return detail::ExpWide<>(value);
}

__device__ inline float Fmod(float value, float modulus) {
    return fmodf(value, modulus);
}

}  // namespace forevervalidator::simulation::hip::exact

#endif
