#pragma once

#include <cfloat>
#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_TRIGGER_DISTANCE_HD __host__ __device__
#else
#define FV_TRIGGER_DISTANCE_HD
#endif

namespace forevervalidator::experimental::car_trigger_distance {

// The trigger contact metric is intentionally the same one-sided signed
// metric as the exact CPU evaluator, not centre-to-surface distance. A
// back-facing triangle returns DBL_MAX and is ignored by the reducer.
// For anisotropic shapes this preserves the game's unit-ellipsoid contact
// metric, not a claim about a globally closest Euclidean point.
struct Vec {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

FV_TRIGGER_DISTANCE_HD inline Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FV_TRIGGER_DISTANCE_HD inline Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FV_TRIGGER_DISTANCE_HD inline Vec operator*(Vec a, double s) { return {a.x * s, a.y * s, a.z * s}; }
FV_TRIGGER_DISTANCE_HD inline double Dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FV_TRIGGER_DISTANCE_HD inline Vec Cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
FV_TRIGGER_DISTANCE_HD inline Vec Scale(Vec a, Vec b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }

// Where a trigger is: on a block that moves, what takes its points from where
// the map places them (FV's BlockMotionTransform).
struct Placement {
    Vec axisX{1.0, 0.0, 0.0};
    Vec axisY{0.0, 1.0, 0.0};
    Vec axisZ{0.0, 0.0, 1.0};
    Vec translation{};
    bool moves = false;

    FV_TRIGGER_DISTANCE_HD Vec Moved(Vec rest) const {
        return moves ? axisX * rest.x + axisY * rest.y + axisZ * rest.z + translation : rest;
    }
    FV_TRIGGER_DISTANCE_HD Vec AtRest(Vec point) const {
        const Vec from = point - translation;
        return moves ? Vec{Dot(axisX, from), Dot(axisY, from), Dot(axisZ, from)} : point;
    }
};

// Closest point of triangle abc to the origin (Ericson, Real-Time Collision
// Detection, 5.1.5).
FV_TRIGGER_DISTANCE_HD inline Vec ClosestToOrigin(Vec a, Vec b, Vec c) {
    const Vec ab = b - a;
    const Vec ac = c - a;
    const Vec ap = a * -1.0;
    const double d1 = Dot(ab, ap);
    const double d2 = Dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;
    const Vec bp = b * -1.0;
    const double d3 = Dot(ab, bp);
    const double d4 = Dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return b;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        return a + ab * (d1 / (d1 - d3));
    }
    const Vec cp = c * -1.0;
    const double d5 = Dot(ab, cp);
    const double d6 = Dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return c;
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        return a + ac * (d2 / (d2 - d6));
    }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    const double denominator = 1.0 / (va + vb + vc);
    return a + ab * (vb * denominator) + ac * (vc * denominator);
}

// A triangle in a shape's unit-sphere space (its corners moved into the
// shape's frame and scaled by its radii) against the sphere: the gap in
// metres, or minus how deep they overlap (a touch the game did not count).
// As the game looks for contacts, a shape only meets a triangle's front (its
// corners turn counter-clockwise seen from the shape's centre): behind its
// plane, nothing (the largest double).
FV_TRIGGER_DISTANCE_HD inline double UnitTriangleDistance(Vec a, Vec b, Vec c, Vec radii) {
    const Vec normal = Cross(b - a, c - a);
    if (Dot(a, normal) > 0.0) return DBL_MAX;
    const Vec closest = ClosestToOrigin(a, b, c);
    const double length = sqrt(Dot(closest, closest));
    if (length > 1.0) {
        const Vec gap = Scale(closest - closest * (1.0 / length), radii);
        return sqrt(Dot(gap, gap));
    }
    // (through the centre: as deep as the shape is along the normal)
    const double normalLength = sqrt(Dot(normal, normal));
    const Vec out = length > 1e-12 ? closest * (1.0 / length)
            : normalLength > 0.0 ? normal * (-1.0 / normalLength) : Vec{0.0, 1.0, 0.0};
    const Vec depth = Scale(out - closest, radii);
    return -sqrt(Dot(depth, depth));
}

struct Quat {
    double x = 0.0, y = 0.0, z = 0.0, w = 1.0;
};

FV_TRIGGER_DISTANCE_HD inline Quat Multiply(Quat a, Quat b) {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}

FV_TRIGGER_DISTANCE_HD inline Vec Rotate(Quat q, Vec v) {
    const Vec axis{q.x, q.y, q.z};
    const Vec t = Cross(axis, v) * 2.0;
    return v + t * q.w + Cross(axis, t);
}

struct Pose {
    Vec center;
    Vec radii;
    Vec inverseRadii;
    Quat inverseRotation;  // static shape orientation
    Vec axisX, axisY, axisZ;  // world axes from a native wheel's current transform
    bool movingWheel = false;
};

FV_TRIGGER_DISTANCE_HD inline Pose BodyPose(
        Vec position, Quat rotation, Vec localCenter, Quat localRotation, Vec radii) {
    const Quat world = Multiply(rotation, localRotation);
    return {position + Rotate(rotation, localCenter), radii,
            {1.0 / radii.x, 1.0 / radii.y, 1.0 / radii.z},
            {-world.x, -world.y, -world.z, world.w}, {}, {}, {}, false};
}

FV_TRIGGER_DISTANCE_HD inline Pose WheelPose(
        Vec position, Quat rotation, Vec localCenter,
        Vec localAxisX, Vec localAxisY, Vec localAxisZ, Vec radii) {
    Pose pose{};
    pose.center = position + Rotate(rotation, localCenter);
    pose.radii = radii;
    pose.axisX = Rotate(rotation, localAxisX);
    pose.axisY = Rotate(rotation, localAxisY);
    pose.axisZ = Rotate(rotation, localAxisZ);
    pose.movingWheel = true;
    return pose;
}

FV_TRIGGER_DISTANCE_HD inline Vec IntoUnitSpace(const Pose &pose, Vec vertex) {
    const Vec offset = vertex - pose.center;
    return pose.movingWheel
            ? Vec{Dot(pose.axisX, offset) / pose.radii.x,
                  Dot(pose.axisY, offset) / pose.radii.y,
                  Dot(pose.axisZ, offset) / pose.radii.z}
            : Scale(Rotate(pose.inverseRotation, offset), pose.inverseRadii);
}

FV_TRIGGER_DISTANCE_HD inline double Measure(const Pose &pose, Vec a, Vec b, Vec c) {
    return UnitTriangleDistance(IntoUnitSpace(pose, a), IntoUnitSpace(pose, b),
                                IntoUnitSpace(pose, c), pose.radii);
}

}  // namespace forevervalidator::experimental::car_trigger_distance

#undef FV_TRIGGER_DISTANCE_HD
