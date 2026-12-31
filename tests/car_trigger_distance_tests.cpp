#include <forevervalidator/experimental/car_trigger_distance.h>

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

using forevervalidator::experimental::car_trigger_distance::UnitTriangleDistance;
using forevervalidator::experimental::car_trigger_distance::Vec;

namespace {

void Check(bool valid, const char *description) {
    if (valid) return;
    std::cerr << description << '\n';
    std::exit(1);
}

double Face(double z, Vec radii, bool reversed = false) {
    const Vec a{-3, -3, z};
    const Vec b{ 0,  3, z};
    const Vec c{ 3, -3, z};
    return reversed ? UnitTriangleDistance(a, c, b, radii)
                    : UnitTriangleDistance(a, b, c, radii);
}

// The small numbers that leave out the pairs that cannot be the nearest: as
// near to Measure's as they say, on every kind of triangle and from every way.
void CheckRough() {
    namespace distance = forevervalidator::experimental::car_trigger_distance;
    std::mt19937 random(20261230u);
    const auto uniform = [&](double low, double high) {
        return low + (high - low) * (random() / 4294967296.0);
    };
    const auto about = [&](double low, double high) { return std::exp(uniform(std::log(low), std::log(high))); };
    const auto direction = [&]() -> Vec {
        for (;;) {
            const Vec v{uniform(-1, 1), uniform(-1, 1), uniform(-1, 1)};
            const double square = distance::Dot(v, v);
            if (square > 1e-4 && square <= 1.0) return v * (1.0 / std::sqrt(square));
        }
    };
    const auto turn = [&]() -> distance::RoughQuat {
        const Vec axis = random() % 4u == 0u ? Vec{0, 1, 0} : direction();
        const double half = random() % 8u == 0u ? 0.0 : uniform(-3.2, 3.2);
        const double sine = std::sin(half);
        return {static_cast<float>(axis.x * sine), static_cast<float>(axis.y * sine),
                static_cast<float>(axis.z * sine), static_cast<float>(std::cos(half))};
    };
    unsigned long long measured = 0u, touching = 0u, behind = 0u, unsure = 0u, lines = 0u;
    unsigned long long measuredFinely = 0u;
    double closestCall = 0.0, closestFineCall = 0.0, fineErrors = 0.0, roughErrors = 0.0;
    for (unsigned number = 0u; number < 1500000u; ++number) {
        const auto grid = [&](double value) { return random() % 2u == 0u ? std::round(value / 8.0) * 8.0 : value; };
        const Vec position{static_cast<float>(uniform(0, 8000)), static_cast<float>(uniform(0, 300)),
                           static_cast<float>(uniform(0, 8000))};
        const auto car = turn(), local = turn();
        const Vec radii{static_cast<float>(uniform(0.15, 1.6)), static_cast<float>(uniform(0.15, 1.6)),
                        static_cast<float>(uniform(0.15, 1.6))};
        const Vec center{static_cast<float>(uniform(-1.2, 1.2)), static_cast<float>(uniform(-1, 1)),
                         static_cast<float>(uniform(-2.5, 2.5))};
        const distance::Quat carExactly{car.x, car.y, car.z, car.w};
        const bool wheel = number % 2u == 0u;
        const auto axis = [&](Vec unit) {
            const auto turned = distance::Rotate(local, distance::Rough(unit));
            return Vec{turned.x, turned.y, turned.z};
        };
        const Vec x = axis({1, 0, 0}), y = axis({0, 1, 0}), z = axis({0, 0, 1});
        const auto pose = wheel ? distance::WheelPose(position, carExactly, center, x, y, z, radii)
                                : distance::BodyPose(position, carExactly, center,
                                                     {local.x, local.y, local.z, local.w}, radii);
        const auto rough = distance::MakeRoughShape(
                distance::Rotate(car, distance::Rough(center)), distance::Rotate(car, distance::Rough(x)),
                distance::Rotate(car, distance::Rough(y)), distance::Rotate(car, distance::Rough(z)),
                distance::Rough(radii));
        const double way = number % 3u == 0u ? about(1.0, 9000.0) : about(0.01, 30.0), size = about(0.02, 60.0);
        const Vec at = position + direction() * way;
        Vec corners[3];
        for (Vec &corner : corners) corner = {grid(at.x + uniform(-size, size)), grid(at.y + uniform(-size, size)),
                                              grid(at.z + uniform(-size, size))};
        if (number % 16u == 0u) corners[2] = corners[1] + (corners[0] - corners[1]) * uniform(-0.5, 1.5);
        if (number % 64u == 1u) corners[2] = corners[1];
        const double exactly = distance::Measure(pose, corners[0], corners[1], corners[2]);
        const auto nearly = distance::MeasureRoughly(rough, distance::Rough(corners[0] - position),
                                                     distance::Rough(corners[1] - position),
                                                     distance::Rough(corners[2] - position));
        const bool looksFinely = number % 8u < 2u;
        distance::FineDistance finely{};
        if (looksFinely) {
            const auto at = [](float value) { return distance::Fine{value, 0.0f}; };
            const distance::FineQuat rotation{at(car.x), at(car.y), at(car.z), at(car.w)};
            const auto shape = wheel ? distance::FineWheelShape(rotation, center, x, y, z, radii)
                                     : distance::FineBodyShape(rotation, center, {local.x, local.y, local.z, local.w}, radii);
            const auto from = distance::FineOf(position);
            finely = distance::MeasureFinely(shape, distance::FineOf(corners[0]) - from, distance::FineOf(corners[1]) - from,
                                             distance::FineOf(corners[2]) - from);
        }
        // (no number: a triangle without an area, which nobody counts)
        if (exactly == DBL_MAX || std::isnan(exactly)) {
            Check(!nearly.isInFront, "a triangle that does not count was taken for one in front");
            Check(!finely.isInFront, "a triangle that does not count was taken for one in front (finely)");
            ++behind;
            continue;
        }
        Check(!nearly.isBehind, "a triangle in front of the shape was left out");
        if (!nearly.isInFront) ++unsure;
        if (looksFinely) {
            Check(!finely.isBehind, "a triangle in front of the shape was left out (finely)");
            if (finely.error != FLT_MAX) {
                const double off = std::abs((static_cast<double>(finely.metres.high) - exactly) + finely.metres.low) / finely.error;
                if (!(off <= 1.0)) std::cerr << number << ": " << finely.metres.high << " for " << exactly << ", said " << finely.error << ", " << off << " of it\n";
                Check(off <= 1.0 || (exactly <= 0.0 && finely.metres.high <= finely.error), "a distance was farther off than it said (finely)");
                if (off > closestFineCall && exactly > 0.0) closestFineCall = off;
                ++measuredFinely;
                fineErrors += finely.error;
                roughErrors += nearly.error;
            }
        }
        if (exactly <= 0.0) {
            Check(nearly.metres - nearly.error <= 0.0, "a touch was taken for a gap");
            ++touching;
            continue;
        }
        if (nearly.error == FLT_MAX) {
            ++lines;
            continue;
        }
        ++measured;
        const double off = std::abs(nearly.metres - exactly) / nearly.error;
        if (!(off <= 1.0)) std::cerr << number << ": " << nearly.metres << " for " << exactly << ", said " << nearly.error << '\n';
        Check(off <= 1.0, "a distance was farther off than it said");
        if (off > closestCall) closestCall = off;
    }
    Check(measured > 300000u && touching > 10000u && behind > 300000u, "the cases were not all kinds");
    std::cout << "rough distances: " << measured << " gaps, " << touching << " touches, " << behind << " from behind, "
              << lines << " without a width, " << unsure << " unsure of their side; the farthest off was " << closestCall << " of what it said\n"
              << "fine distances: " << measuredFinely << ", the farthest off was " << closestFineCall << " of what it said, "
              << fineErrors / static_cast<double>(measuredFinely) << " m on average, not " << roughErrors / static_cast<double>(measuredFinely) << "\n";
}

}  // namespace

int main() {
    CheckRough();
    const Vec radii{2, 3, 4};
    Check(Face(1.5, radii) == 2.0, "approaching an anisotropic shape reports scaled clearance");
    Check(Face(0.5, radii) == -2.0, "overlap reports negative penetration");
    Check(Face(0.0, radii) == -4.0, "through the centre uses front normal and the corresponding radius");
    Check(Face(1.0, radii) == 0.0 && std::signbit(Face(1.0, radii)), "contact keeps signed zero");
    Check(Face(1.5, radii, true) == DBL_MAX, "back-facing triangle is absent");
    Check(Face(-1.5, radii) == DBL_MAX, "triangle reached from behind is absent");

    const double vertex = UnitTriangleDistance({3, 0, 1}, {3, 2, 1}, {5, 0, 1}, {1, 1, 1});
    Check(std::abs(vertex - (std::sqrt(10.0) - 1.0)) < 1e-14,
          "corner region is not the distance to the infinite plane");
    const double edge = UnitTriangleDistance({2, -3, 1}, {2, 3, 1}, {5, 0, 1}, {1, 1, 1});
    Check(std::abs(edge - (std::sqrt(5.0) - 1.0)) < 1e-14,
          "edge region selects the actual closest point on the edge");
    namespace distance = forevervalidator::experimental::car_trigger_distance;
    const distance::Quat turned{0, 0, std::sqrt(0.5), std::sqrt(0.5)};
    const Vec a{-3, 1.5, -3}, b{3, 1.5, -3}, c{0, 1.5, 3};
    const auto body = distance::BodyPose({}, turned, {}, {}, {0.2, 0.3, 0.4});
    const auto lifted = distance::WheelPose({}, turned, {1.15, 0, 0},
                                            {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.4, 0.3, 0.2});
    const auto compressed = distance::WheelPose({}, turned, {1.05, 0, 0},
                                                {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.4, 0.3, 0.2});
    Check(std::abs(distance::Measure(body, a, b, c) - 1.3) < 1e-14,
          "rotated chassis radius did not follow body orientation");
    Check(std::abs(distance::Measure(lifted, a, b, c) + 0.05) < 1e-14 &&
          std::abs(distance::Measure(compressed, a, b, c) - 0.05) < 1e-14,
          "moving wheel contact did not cross the plane while the chassis stayed away");
    std::cout << "signed trigger geometry: face, depth, contact, winding, corner, edge and moving pose passed\n";
}
