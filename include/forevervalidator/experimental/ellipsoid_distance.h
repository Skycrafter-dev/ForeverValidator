#ifndef FOREVERVALIDATOR_EXPERIMENTAL_ELLIPSOID_DISTANCE_H
#define FOREVERVALIDATOR_EXPERIMENTAL_ELLIPSOID_DISTANCE_H

// The distance from a point to an ellipsoid's surface (a wheel's collision
// shape, for ForeverTAS's conditions), the same code on the host and on the
// device.

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_ELLIPSOID_HD __host__ __device__
#else
#include <cmath>
#define FV_ELLIPSOID_HD
#endif

namespace forevervalidator::experimental {

// The point in the ellipsoid's axes (relative to its centre, along its
// three axes), the radii along them (> 0). Below 0 inside it, as deep as the
// nearest point of its surface is. The nearest point x of a point y is
// x_i = r_i² y_i / (t + r_i²) for the t that puts x on the surface, found by
// halving (t > -min r_i²; with the point on the plane of the shortest axis,
// inside, the nearest point may leave that plane: t = -min r_i² then).
FV_ELLIPSOID_HD inline double PointEllipsoidDistance(double x, double y, double z,
                                                     double rx, double ry, double rz) {
    const double p[3] = {fabs(x), fabs(y), fabs(z)};
    const double r[3] = {rx, ry, rz};
    int shortest = 0;
    for (int i = 1; i < 3; ++i) {
        if (r[i] < r[shortest]) shortest = i;
    }
    const double floor = -r[shortest] * r[shortest];
    const auto excess = [&](double t) {   // (Σ (r_i p_i / (t + r_i²))² - 1)
        double sum = 0.0;
        for (int i = 0; i < 3; ++i) {
            if (p[i] == 0.0) continue;
            const double q = r[i] * p[i] / (t + r[i] * r[i]);
            sum += q * q;
        }
        return sum - 1.0;
    };
    double nearest[3];
    bool onFloor = false;
    if (p[shortest] == 0.0) {
        // (the shortest axis' term is 0 all the way to the floor)
        bool finite = true;
        for (int i = 0; i < 3; ++i) {
            if (p[i] != 0.0 && r[i] * r[i] + floor <= 0.0) finite = false;
        }
        onFloor = finite && excess(floor) <= 0.0;
    }
    if (onFloor) {
        double left = 1.0;
        for (int i = 0; i < 3; ++i) {
            if (i == shortest) continue;
            const double r2 = r[i] * r[i];
            nearest[i] = r2 + floor > 0.0 ? r2 * p[i] / (r2 + floor) : 0.0;
            left -= (nearest[i] / r[i]) * (nearest[i] / r[i]);
        }
        nearest[shortest] = r[shortest] * sqrt(left > 0.0 ? left : 0.0);
    } else {
        double norm = sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        double longest = r[0] > r[1] ? r[0] : r[1];
        longest = longest > r[2] ? longest : r[2];
        double low = floor;
        double high = longest * norm;   // (excess <= 0 there)
        for (int step = 0; step < 200; ++step) {
            const double middle = 0.5 * (low + high);
            if (middle <= low || middle >= high) break;
            (excess(middle) > 0.0 ? low : high) = middle;
        }
        const double t = 0.5 * (low + high);
        for (int i = 0; i < 3; ++i) nearest[i] = r[i] * r[i] * p[i] / (t + r[i] * r[i]);
    }
    const double dx = nearest[0] - p[0];
    const double dy = nearest[1] - p[1];
    const double dz = nearest[2] - p[2];
    const double distance = sqrt(dx * dx + dy * dy + dz * dz);
    const double inside = (p[0] / r[0]) * (p[0] / r[0]) + (p[1] / r[1]) * (p[1] / r[1]) +
                          (p[2] / r[2]) * (p[2] / r[2]);
    return inside < 1.0 ? -distance : distance;
}

// A wheel's collision shape where the car is (the conditions' distance to
// car.wheels.*.geometry): the body's pose and the wheel's pose on the body,
// each as basis X, Y, Z and translation (a point is its coordinates times
// the basis plus the translation), the radii along the wheel's axes. The
// point goes into the body's axes, then the wheel's, in doubles.
FV_ELLIPSOID_HD inline double WheelShapeDistance(const float body[12], const float wheel[12],
                                                 double rx, double ry, double rz,
                                                 double x, double y, double z) {
    const double dx = x - body[9], dy = y - body[10], dz = z - body[11];
    double local[3];
    for (int i = 0; i < 3; ++i) {
        local[i] = dx * body[3 * i] + dy * body[3 * i + 1] + dz * body[3 * i + 2] - wheel[9 + i];
    }
    double shape[3];
    for (int i = 0; i < 3; ++i) {
        shape[i] = local[0] * wheel[3 * i] + local[1] * wheel[3 * i + 1] + local[2] * wheel[3 * i + 2];
    }
    return PointEllipsoidDistance(shape[0], shape[1], shape[2], rx, ry, rz);
}

}  // namespace forevervalidator::experimental

#endif
