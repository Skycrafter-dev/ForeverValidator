// The graphics cards' functions in pairs of binary32 values
// (cuda_exact_math.cuh) give what the binary64 way gives, bit for bit, on the
// processor. Every 997th binary32 value by default; with an argument every
// n-th: 1 is all of them (some ten minutes on one core).
#include "simulation/backends/cuda/cuda_code_on_processor.h"

#include "simulation/backends/cuda/cuda_exact_math.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace {

using namespace forevervalidator::simulation;
namespace exact = cuda::exact;

unsigned failures = 0u;

void Check(const char *what, std::uint32_t input, std::uint32_t is,
           std::uint32_t expected) {
    if (is == expected) return;
    if (++failures <= 20u) {
        std::printf("%s of %08x is %08x, not %08x\n", what, input, is,
                    expected);
    }
}

void Check(const char *what, std::uint32_t input, float is, float expected) {
    Check(what, input, __float_as_uint(is), __float_as_uint(expected));
}

std::uint32_t TruncateWide(float value) {
    if (!std::isfinite(value) || std::fabs(value) >= 18446744073709551616.0) {
        return 0u;
    }
    const std::uint32_t magnitude = static_cast<std::uint32_t>(
            std::fmod(std::fabs(std::trunc(static_cast<double>(value))),
                      4294967296.0));
    return std::signbit(value) ? 0u - magnitude : magnitude;
}

}  // namespace

int main(int argc, char **argv) {
    const std::uint32_t step =
            argc > 1 ? static_cast<std::uint32_t>(std::atoi(argv[1])) : 997u;
    if (step == 0u) return 2;
    for (std::uint64_t bits = 0u; bits <= 0xffffffffu; bits += step) {
        const std::uint32_t input = static_cast<std::uint32_t>(bits);
        const float value = __uint_as_float(input);
        Check("the whole part", input, exact::TruncateToUint32Modulo(value),
              TruncateWide(value));
        // (beyond, the binary64 way itself)
        if (std::fabs(value) > 70.0f) continue;
        const float sine = exact::detail::SinWide<>(value);
        const float cosine = exact::detail::CosWide<>(value);
        Check("Sin", input, exact::Sin(value), sine);
        Check("Cos", input, exact::Cos(value), cosine);
        const exact::SinCosResult both = exact::SinCos(value);
        Check("SinCos, sine", input, both.sine, sine);
        Check("SinCos, cosine", input, both.cosine, cosine);
        Check("Asin", input, exact::Asin(value),
              exact::detail::AsinWide<>(value));
    }
    std::mt19937 random(20261229u);
    for (unsigned count = 0u; count < 4000000u; ++count) {
        std::uint32_t left = random();
        std::uint32_t right = random();
        // A third of them have a quotient next to or in the subnormals.
        if (count % 3u == 0u) left &= 0x81ffffffu;
        const float first = __uint_as_float(left);
        const float second = __uint_as_float(right);
        Check("DivideRounded", left, exact::DivideRounded(first, second),
              exact::FromDouble(static_cast<double>(first) /
                                static_cast<double>(second)));
    }
    // Speeds, normals and roots of the sizes that a car has them in, all four sides; a tenth of them of any size.
    for (unsigned count = 0u; count < 4000000u * (step == 1u ? 100u : 1u); ++count) {
        std::uint32_t up = random(), along = random();
        if (count % 10u != 0u) {
            up = (up & 0x807fffffu) | (0x70u + (up >> 23u & 0x1fu)) << 23u;
            along = (along & 0x807fffffu) | (0x70u + (along >> 23u & 0x1fu)) << 23u;
        }
        const float y = __uint_as_float(up), x = __uint_as_float(along);
        Check("Atan2", up, exact::Atan2(y, x), exact::detail::Atan2Wide<>(y, x));
    }
    if (failures != 0u) {
        std::printf("%u differences\n", failures);
        return 1;
    }
    std::printf("no difference\n");
    return 0;
}
