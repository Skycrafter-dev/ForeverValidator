// The atan2 and the asin by which searches judge (angles of the car in
// conditions, custom targets, poses and gates; not the physics): the same
// binary64 number on the processor, CUDA and HIP, whose own differ in the last
// bit from each other and from one version of a library to the next.
//
// The number is the exact angle, rounded to the nearest binary64. A first way
// knows it to 2^-61 of itself; where that leaves open to which side it rounds
// (about 1 of 500) a second way goes on in pairs of numbers, to about 2^-100.
// All is made of +, -, *, / and sqrt, which are rounded alike everywhere.
// Needs a compiler that does not contract a * b + c.
#ifndef FOREVERVALIDATOR_EXPERIMENTAL_SEARCH_ANGLE_H
#define FOREVERVALIDATOR_EXPERIMENTAL_SEARCH_ANGLE_H

#include <cmath>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_SEARCH_ANGLE_HD __host__ __device__ inline
#else
#define FV_SEARCH_ANGLE_HD inline
#endif
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define FV_SEARCH_ANGLE_ON_DEVICE 1
#define FV_SEARCH_ANGLE_RARE FV_SEARCH_ANGLE_HD
// (one of it for a kernel: put in place eight times, it was 2 KB of each thread's stack and as much code)
#if defined(__CUDACC__)
#define FV_SEARCH_ANGLE_ONCE __host__ __device__ __noinline__ inline
#else
#define FV_SEARCH_ANGLE_ONCE FV_SEARCH_ANGLE_HD
#endif
#else
#define FV_SEARCH_ANGLE_ON_DEVICE 0
#define FV_SEARCH_ANGLE_ONCE FV_SEARCH_ANGLE_HD
#if defined(__GNUC__) || defined(__clang__)
#define FV_SEARCH_ANGLE_RARE FV_SEARCH_ANGLE_HD __attribute__((noinline, cold))
#else
#define FV_SEARCH_ANGLE_RARE FV_SEARCH_ANGLE_HD
#endif
#endif
#if defined(__clang__)
#define FV_SEARCH_ANGLE_AS_WRITTEN _Pragma("clang fp contract(off)")
#else
#define FV_SEARCH_ANGLE_AS_WRITTEN
#endif

namespace forevervalidator::experimental {

namespace search_angle {

// high + low, where low is what rounding took from high.
struct Pair {
    double high, low;
};

FV_SEARCH_ANGLE_HD Pair Sum(double a, double b) {
    FV_SEARCH_ANGLE_AS_WRITTEN
    const double high = a + b;
    const double ofB = high - a;
    return {high, (a - (high - ofB)) + (b - ofB)};
}
// Where |a| >= |b| or a is 0.
FV_SEARCH_ANGLE_HD Pair OrderedSum(double a, double b) {
    FV_SEARCH_ANGLE_AS_WRITTEN
    const double high = a + b;
    return {high, b - (high - a)};
}
// The remainder is a binary64 number, whichever way it is found.
FV_SEARCH_ANGLE_HD Pair Product(double a, double b) {
    FV_SEARCH_ANGLE_AS_WRITTEN
    const double high = a * b;
#if FV_SEARCH_ANGLE_ON_DEVICE
    return {high, ::fma(a, b, -high)};
#elif defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))
    return {high, __builtin_fma(a, b, -high)};
#else
    constexpr double Half = 134217729.0;   // 2^27 + 1
    const double wideA = Half * a, wideB = Half * b;
    const double upperA = wideA - (wideA - a), upperB = wideB - (wideB - b);
    const double lowerA = a - upperA, lowerB = b - upperB;
    return {high, ((upperA * upperB - high) + upperA * lowerB + lowerA * upperB) + lowerA * lowerB};
#endif
}
FV_SEARCH_ANGLE_HD Pair Sum(Pair a, Pair b) {
    FV_SEARCH_ANGLE_AS_WRITTEN
    const Pair high = Sum(a.high, b.high), low = Sum(a.low, b.low);
    const Pair both = OrderedSum(high.high, high.low + low.high);
    return OrderedSum(both.high, both.low + low.low);
}
FV_SEARCH_ANGLE_HD Pair Product(Pair a, Pair b) {
    FV_SEARCH_ANGLE_AS_WRITTEN
    const Pair high = Product(a.high, b.high);
    return OrderedSum(high.high, high.low + (a.high * b.low + a.low * b.high));
}

inline constexpr double Pi = 0x1.921fb54442d18p+1, PiLow = 0x1.1a62633145c07p-53;
inline constexpr double HalfPi = 0x1.921fb54442d18p+0, HalfPiLow = 0x1.1a62633145c07p-54;

// base + sign * the arctangent of t, whose |t| is at most 1/32.
FV_SEARCH_ANGLE_RARE double SumInPairs(Pair base, double sign, Pair t) {
    FV_SEARCH_ANGLE_AS_WRITTEN
    const Pair square = Product(t, t);
    Pair series{0.0, 0.0};
    for (int odd = 25; odd >= 3; odd -= 2) {
        const double divisor = static_cast<double>(odd);
        const double part = 1.0 / divisor;
        const Pair whole = Product(part, divisor);
        Pair term{part, ((1.0 - whole.high) - whole.low) / divisor};
        if ((odd & 2) != 0) term = {-term.high, -term.low};
        series = Product(square, Sum(term, series));
    }
    Pair angle = Sum(t, Product(t, series));
    if (sign < 0.0) angle = {-angle.high, -angle.low};
    const Pair result = Sum(base, angle);
    return result.high + result.low;
}

// The angle, 0 to pi, of a point next to an axis: along >= up > 0, neither
// tiny against the other nor near a binary64's limits. fromUp: the axis is the
// vertical one. toLeft: the point is on the side of negative x.
FV_SEARCH_ANGLE_ONCE double AngleOf(Pair up, Pair along, bool fromUp, bool toLeft) {
    FV_SEARCH_ANGLE_AS_WRITTEN
    // The arctangents of 0, 1/16 to 1.
    static constexpr Pair arctangents[17] = {
            {0x0.0p+0, 0x0.0p+0},
            {0x1.ff55bb72cfdeap-5, -0x1.c934d86d23f1dp-60},
            {0x1.fd5ba9aac2f6ep-4, -0x1.cd37686760c17p-59},
            {0x1.7b97b4bce5b02p-3, 0x1.347b0b4f881cap-58},
            {0x1.f5b75f92c80ddp-3, 0x1.8ab6e3cf7afbdp-57},
            {0x1.362773707ebccp-2, -0x1.963a544b672d8p-57},
            {0x1.6f61941e4def1p-2, -0x1.c63aae6f6e918p-56},
            {0x1.a64eec3cc23fdp-2, -0x1.24dec1b50b7ffp-56},
            {0x1.dac670561bb4fp-2, 0x1.a2b7f222f65e2p-56},
            {0x1.0657e94db30d0p-1, -0x1.d5b495f6349e6p-56},
            {0x1.1e00babdefeb4p-1, -0x1.928df287a668fp-58},
            {0x1.345f01cce37bbp-1, 0x1.1021137c71102p-55},
            {0x1.4978fa3269ee1p-1, 0x1.2419a87f2a458p-56},
            {0x1.5d58987169b18p-1, 0x1.0028e4bc5e7cap-57},
            {0x1.700a7c5784634p-1, -0x1.8c34d25aadef6p-56},
            {0x1.819d0b7158a4dp-1, -0x1.bf76229d3b917p-56},
            {0x1.921fb54442d18p-1, 0x1.1a62633145c07p-55},
    };
    const int sixteenths = static_cast<int>(up.high / along.high * 16.0 + 0.5);
    const double near = static_cast<double>(sixteenths) * 0.0625;
    // t = (up - near * along) / (along + near * up)
    const Pair less = Product(near, along.high), more = Product(near, up.high);
    const Pair rest = Sum(up.high, -less.high);
    const double restLow = (rest.low - less.low) + (up.low - near * along.low);
    const Pair whole = OrderedSum(along.high, more.high);
    const double wholeLow = (whole.low + more.low) + (along.low + near * up.low);
    const double t = rest.high / whole.high;
    const Pair back = Product(t, whole.high);
    const double tLow = ((((rest.high - back.high) - back.low) + restLow) - t * wholeLow) / whole.high;

    Pair base = arctangents[sixteenths];
    const bool turnsBack = fromUp != toLeft;
    const double sign = turnsBack ? -1.0 : 1.0;
    if (fromUp || toLeft) {
        const Pair sum = OrderedSum(fromUp ? HalfPi : Pi, sign * base.high);
        base = {sum.high, sum.low + ((fromUp ? HalfPiLow : PiLow) + sign * base.low)};
    }
    const double square = t * t;
    double series = 1.0 / 13.0;
    series = -1.0 / 11.0 + square * series;
    series = 1.0 / 9.0 + square * series;
    series = -1.0 / 7.0 + square * series;
    series = 1.0 / 5.0 + square * series;
    series = -1.0 / 3.0 + square * series;
    const Pair sum = OrderedSum(base.high, sign * t);
    const double low = ((sum.low + base.low) + sign * (tLow - tLow * square)) + sign * (t * (square * series));
    const double open = sum.high * 0x1p-61;
    const double least = sum.high + (low - open), most = sum.high + (low + open);
    if (least == most) return least;
    return SumInPairs(base, sign, OrderedSum(t, tLow));
}

}  // namespace search_angle

FV_SEARCH_ANGLE_HD double SearchAtan2(double y, double x) {
    FV_SEARCH_ANGLE_AS_WRITTEN
    constexpr double NoNumber = std::numeric_limits<double>::quiet_NaN();
    if (x != x || y != y) return NoNumber;
    const bool toLeft = ::copysign(1.0, x) < 0.0;
    double up = ::fabs(y), along = ::fabs(x);
    if (up == 0.0) return ::copysign(toLeft ? search_angle::Pi : 0.0, y);
    const bool fromUp = up > along;
    if (fromUp) {
        const double kept = up;
        up = along;
        along = kept;
    }
    const double quotient = up == along ? 1.0 : up / along;   // both may be infinite
    if (quotient < 0x1p-60) {
        return ::copysign(fromUp ? search_angle::HalfPi : toLeft ? search_angle::Pi : quotient, y);
    }
    if (up == along) {
        up = along = 1.0;
    } else if (along > 0x1p+400) {
        up *= 0x1p-600;
        along *= 0x1p-600;
    } else if (along < 0x1p-400) {
        up *= 0x1p+600;
        along *= 0x1p+600;
    }
    return ::copysign(search_angle::AngleOf({up, 0.0}, {along, 0.0}, fromUp, toLeft), y);
}

FV_SEARCH_ANGLE_HD double SearchAsin(double sine) {
    FV_SEARCH_ANGLE_AS_WRITTEN
    const double up = ::fabs(sine);
    constexpr double NoNumber = std::numeric_limits<double>::quiet_NaN();
    if (!(up <= 1.0)) return NoNumber;
    if (up < 0x1p-27) return sine;
    if (up == 1.0) return ::copysign(search_angle::HalfPi, sine);
    // The cosine: the root of 1 - up * up, which is above 2^-53.
    const search_angle::Pair square = search_angle::Product(up, up);
    const search_angle::Pair rest = search_angle::OrderedSum(1.0, -square.high);
    const search_angle::Pair left = search_angle::OrderedSum(rest.high, rest.low - square.low);
    const double root = ::sqrt(left.high);
    const search_angle::Pair back = search_angle::Product(root, root);
    const double rootLow = (((left.high - back.high) - back.low) + left.low) / (root + root);
    const search_angle::Pair cosine = search_angle::OrderedSum(root, rootLow);
    const bool fromUp = up > cosine.high;
    return ::copysign(fromUp ? search_angle::AngleOf(cosine, {up, 0.0}, true, false)
                             : search_angle::AngleOf({up, 0.0}, cosine, false, false),
                      sine);
}

}  // namespace forevervalidator::experimental

#undef FV_SEARCH_ANGLE_HD
#undef FV_SEARCH_ANGLE_ON_DEVICE
#undef FV_SEARCH_ANGLE_ONCE
#undef FV_SEARCH_ANGLE_RARE
#undef FV_SEARCH_ANGLE_AS_WRITTEN

#endif
