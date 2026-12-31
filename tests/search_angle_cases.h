// Arguments for SearchAtan2 and SearchAsin by number: the same on the processor
// and on a card, made with + and * alone.
#ifndef FOREVERVALIDATOR_TESTS_SEARCH_ANGLE_CASES_H
#define FOREVERVALIDATOR_TESTS_SEARCH_ANGLE_CASES_H

#include <cstdint>
#include <cstring>

#include <forevervalidator/experimental/search_angle.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SEARCH_ANGLE_CASE_HD __host__ __device__ inline
#else
#define SEARCH_ANGLE_CASE_HD inline
#endif

namespace search_angle_cases {

SEARCH_ANGLE_CASE_HD std::uint64_t Mixed(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15u;
    value = (value ^ (value >> 30u)) * 0xbf58476d1ce4e5b9u;
    value = (value ^ (value >> 27u)) * 0x94d049bb133111ebu;
    return value ^ (value >> 31u);
}
SEARCH_ANGLE_CASE_HD double Between(std::uint64_t bits) {   // -1 to 1
    return static_cast<double>(bits >> 11u) * 0x1p-52 - 1.0;
}
SEARCH_ANGLE_CASE_HD double OfBits(std::uint64_t bits) {
    double value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

struct Case {
    double y, x;   // or the sine alone
    bool isAsin;
};

// Kinds: 0 to 2 a car's yaw, pitch and roll from a rotation of floats, 3 a pose's
// angle, 4 any point, 5 any bits, 6 and 7 a sine, anywhere and near 1.
constexpr unsigned Kinds = 8u;
SEARCH_ANGLE_CASE_HD Case At(unsigned kind, std::uint64_t index) {
    const std::uint64_t first = Mixed(index * 8u + kind), second = Mixed(first), third = Mixed(second),
                        fourth = Mixed(third);
    if (kind < 4u) {
        double x = Between(first) * 0.3, y = Between(second), z = Between(third) * 0.3, w = Between(fourth);
        const double length = ::sqrt(x * x + y * y + z * z + w * w);
        x = static_cast<float>(x / length);
        y = static_cast<float>(y / length);
        z = static_cast<float>(z / length);
        w = static_cast<float>(w / length);
        if (kind == 0u) return {2.0 * (w * y + x * z), 1.0 - 2.0 * (x * x + y * y), false};
        if (kind == 1u) return {2.0 * (w * x - y * z), 0.0, true};
        if (kind == 2u) return {2.0 * (w * z + x * y), 1.0 - 2.0 * (x * x + z * z), false};
        return {::sqrt(x * x + y * y + z * z), ::fabs(w), false};
    }
    if (kind == 4u) return {Between(first), Between(second), false};
    if (kind == 5u) {
        // Every other time numbers of a like size, else one is lost against the other.
        const std::uint64_t other = (index & 1u) != 0u ? second
                : (first & 0x7ff0000000000000u) ^ (second & 0x807fffffffffffffu);
        return {OfBits(first), OfBits(other), false};
    }
    if (kind == 6u) return {Between(first), 0.0, true};
    double share = Between(first);
    for (std::uint64_t halves = second % 52u; halves != 0u; --halves) share *= 0.5;
    return {1.0 - ::fabs(share), 0.0, true};
}

// NaNs count alike, as their bits don't matter.
SEARCH_ANGLE_CASE_HD std::uint64_t BitsOf(const Case &its) {
    const double angle = its.isAsin ? forevervalidator::experimental::SearchAsin(its.y)
                                    : forevervalidator::experimental::SearchAtan2(its.y, its.x);
    if (angle != angle) return 0x7ff8000000000000u;
    std::uint64_t bits;
    memcpy(&bits, &angle, sizeof bits);
    return bits;
}
// Summed over a kind's cases this tells one wrong bit of one of them.
SEARCH_ANGLE_CASE_HD std::uint64_t MarkOf(unsigned kind, std::uint64_t index) {
    return Mixed(BitsOf(At(kind, index)) ^ Mixed(index));
}

}  // namespace search_angle_cases

#undef SEARCH_ANGLE_CASE_HD

#endif
