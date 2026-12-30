// The searches' own atan2 and asin give the numbers they gave when they were
// held against 113 bits: 1,000,000 arguments of each kind.
#include <cmath>
#include <cstdio>
#include <limits>

#include "search_angle_cases.h"

namespace {

using forevervalidator::experimental::SearchAsin;
using forevervalidator::experimental::SearchAtan2;

constexpr std::uint64_t Sums[search_angle_cases::Kinds] = {
    0x5021124e3b6630bdu, 0x895a338df5775370u, 0xc9991df77e7f0d79u, 0x19ac4e9782ac1ed3u,
    0x9299737a1791e9f0u, 0xc3bb0153d9dbe3b6u, 0x805b62c1ba5bafc2u, 0x9e8bf922f2825f87u,
};

int failures = 0;

void Expect(const char *what, double found, double expected) {
    if (found == expected && std::signbit(found) == std::signbit(expected)) return;
    if (found != found && expected != expected) return;
    std::printf("%s: %a, expected %a\n", what, found, expected);
    ++failures;
}

}  // namespace

int main() {
    for (unsigned kind = 0u; kind < search_angle_cases::Kinds; ++kind) {
        std::uint64_t sum = 0u;
        for (std::uint64_t index = 0u; index < 1000000u; ++index) sum += search_angle_cases::MarkOf(kind, index);
        if (sum != Sums[kind]) {
            std::printf("kind %u: 0x%016llx\n", kind, static_cast<unsigned long long>(sum));
            ++failures;
        }
    }
    constexpr double none = std::numeric_limits<double>::quiet_NaN();
    constexpr double far = std::numeric_limits<double>::infinity();
    constexpr double least = std::numeric_limits<double>::denorm_min();
    constexpr double most = std::numeric_limits<double>::max();
    constexpr double pi = 0x1.921fb54442d18p+1;
    Expect("0, 0", SearchAtan2(0.0, 0.0), 0.0);
    Expect("-0, 0", SearchAtan2(-0.0, 0.0), -0.0);
    Expect("0, -0", SearchAtan2(0.0, -0.0), pi);
    Expect("-0, -0", SearchAtan2(-0.0, -0.0), -pi);
    Expect("-0, -1", SearchAtan2(-0.0, -1.0), -pi);
    Expect("1, 0", SearchAtan2(1.0, 0.0), pi / 2.0);
    Expect("-1, -0", SearchAtan2(-1.0, -0.0), -pi / 2.0);
    Expect("least, -1", SearchAtan2(least, -1.0), pi);
    Expect("-least, -1", SearchAtan2(-least, -1.0), -pi);
    Expect("least, 1", SearchAtan2(least, 1.0), least);
    Expect("least, least", SearchAtan2(least, least), pi / 4.0);
    Expect("least, most", SearchAtan2(least, most), 0.0);
    Expect("most, -most", SearchAtan2(most, -most), 3.0 * (pi / 4.0));
    Expect("far, far", SearchAtan2(far, far), pi / 4.0);
    Expect("-far, -far", SearchAtan2(-far, -far), -3.0 * (pi / 4.0));
    Expect("far, 1", SearchAtan2(far, 1.0), pi / 2.0);
    Expect("1, far", SearchAtan2(1.0, far), 0.0);
    Expect("-1, -far", SearchAtan2(-1.0, -far), -pi);
    Expect("none, 1", SearchAtan2(none, 1.0), none);
    Expect("1, none", SearchAtan2(1.0, none), none);
    Expect("asin 0", SearchAsin(0.0), 0.0);
    Expect("asin -0", SearchAsin(-0.0), -0.0);
    Expect("asin 1", SearchAsin(1.0), pi / 2.0);
    Expect("asin -1", SearchAsin(-1.0), -pi / 2.0);
    Expect("asin least", SearchAsin(least), least);
    Expect("asin 0.5", SearchAsin(0.5), 0x1.0c152382d7366p-1);
    Expect("asin above 1", SearchAsin(1.0 + 0x1p-52), none);
    Expect("asin none", SearchAsin(none), none);
    if (failures == 0) std::puts("the angles are the exact ones, rounded");
    return failures == 0 ? 0 : 1;
}
