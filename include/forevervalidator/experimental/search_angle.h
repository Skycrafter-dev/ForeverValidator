// An atan2 whose binary64 result is the same on the processor, CUDA and HIP
// (without contraction): the platforms' own differ by an ulp. For what searches
// judge by, not for the physics.
#ifndef FOREVERVALIDATOR_EXPERIMENTAL_SEARCH_ANGLE_H
#define FOREVERVALIDATOR_EXPERIMENTAL_SEARCH_ANGLE_H

#include <cmath>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_SEARCH_ANGLE_HD __host__ __device__ inline
#else
#define FV_SEARCH_ANGLE_HD inline
#endif

namespace forevervalidator::experimental {

struct SearchAngleOffset {
    double high, low;
};

// All offsets are real angle constants, split as nearest binary64
// and rounded residual. Combining one offset with the local correction avoids
// doing two rounded quadrant subtractions.
FV_SEARCH_ANGLE_HD SearchAngleOffset SearchAngleBase(unsigned reduction, bool swapped, bool negativeX) {
    constexpr SearchAngleOffset halfPi{0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54};
    if (reduction == 0u) {
        if (swapped) return halfPi;
        if (!negativeX) return {0.0, 0.0};
        return {0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53};
    }
    if (reduction == 2u) {
        return negativeX ? SearchAngleOffset{0x1.2d97c7f3321d2p+1, 0x1.a79394c9e8a0ap-54}
                         : SearchAngleOffset{0x1.921fb54442d18p-1, 0x1.1a62633145c07p-55};
    }
    // atan(1/2), pi/2 - atan(1/2), pi - atan(1/2), pi/2 + atan(1/2).
    if (!negativeX) {
        return swapped ? SearchAngleOffset{0x1.1b6e192ebbe44p+0, 0x1.b1b466a88828ep-54}
                       : SearchAngleOffset{0x1.dac670561bb4fp-2, 0x1.a2b7f222f65e2p-56};
    }
    return swapped ? SearchAngleOffset{0x1.0468a8ace4df6p+1, 0x1.0620bf7406affp-55}
                   : SearchAngleOffset{0x1.56c6e7397f5aep+1, 0x1.660b64ece6f4bp-53};
}

FV_SEARCH_ANGLE_HD double SearchAtan2(double y, double x) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (x != x || y != y) return std::numeric_limits<double>::quiet_NaN();
    const bool negativeX = ::copysign(1.0, x) < 0.0;
    if (y == 0.0) return ::copysign(negativeX ? 0x1.921fb54442d18p+1 : 0.0, y);
    const double ax = ::fabs(x), ay = ::fabs(y);
    const bool swapped = ay > ax;
    const double larger = swapped ? ay : ax;
    const double smaller = swapped ? ax : ay;
    // Equal magnitudes include (inf, inf). Otherwise the division can't
    // overflow, even for inputs far outside the normal orientation range.
    double r = smaller == larger ? 1.0 : smaller / larger;
    unsigned reduction = 0u;
    if (r > 0.75) {
        r = (r - 1.0) / (r + 1.0);
        reduction = 2u;
    } else if (r > 0.25) {
        r = (r - 0.5) / (1.0 + 0.5*r);
        reduction = 1u;
    }
    if (swapped != negativeX) r = -r;
    // atan of the residual: |r| <= 1/4, so the first omitted alternating
    // term after degree 25 is at most (1/4)^27 / 27. The quotient and summation
    // also round; this is deterministic, not a correctly-rounded libm API.
    const double z = r*r;
    double p = 1.0 / 25.0;
    p = -1.0 / 23.0 + z*p;
    p =  1.0 / 21.0 + z*p;
    p = -1.0 / 19.0 + z*p;
    p =  1.0 / 17.0 + z*p;
    p = -1.0 / 15.0 + z*p;
    p =  1.0 / 13.0 + z*p;
    p = -1.0 / 11.0 + z*p;
    p =  1.0 /  9.0 + z*p;
    p = -1.0 /  7.0 + z*p;
    p =  1.0 /  5.0 + z*p;
    p = -1.0 /  3.0 + z*p;
    const auto offset = SearchAngleBase(reduction, swapped, negativeX);
    return ::copysign(offset.high + (r + (offset.low + r*(z*p))), y);
}
}  // namespace forevervalidator::experimental

#undef FV_SEARCH_ANGLE_HD

#endif
