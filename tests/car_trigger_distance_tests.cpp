#include <forevervalidator/experimental/car_trigger_distance.h>

#include <cmath>
#include <cstdlib>
#include <iostream>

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

}  // namespace

int main() {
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
    std::cout << "signed car-trigger geometry: face, depth, contact, winding, corner and edge passed\n";
}
