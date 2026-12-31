#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>
#if (defined(__SSE2__) || defined(_M_X64)) && !defined(__CUDACC__) && !defined(__HIPCC__)
#include <emmintrin.h>
#endif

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

// Which shape and triangle are the nearest, with small numbers first: a search
// asks for the least of all distances, and Measure takes hundreds of steps for
// each. These here are close enough to tell which pairs cannot be the nearest
// (or touch), and only the others go to Measure. All places are from the car's,
// so their size is that of the way to the trigger.
struct RoughVec {
    float x, y, z;
};
FV_TRIGGER_DISTANCE_HD inline RoughVec operator+(RoughVec a, RoughVec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FV_TRIGGER_DISTANCE_HD inline RoughVec operator-(RoughVec a, RoughVec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FV_TRIGGER_DISTANCE_HD inline RoughVec operator*(RoughVec a, float s) { return {a.x * s, a.y * s, a.z * s}; }
FV_TRIGGER_DISTANCE_HD inline float Dot(RoughVec a, RoughVec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FV_TRIGGER_DISTANCE_HD inline RoughVec Cross(RoughVec a, RoughVec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
FV_TRIGGER_DISTANCE_HD inline RoughVec Rough(Vec a) {
    return {static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(a.z)};
}
FV_TRIGGER_DISTANCE_HD inline RoughVec Lowest(RoughVec a, RoughVec b) {
    return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z};
}
FV_TRIGGER_DISTANCE_HD inline RoughVec Highest(RoughVec a, RoughVec b) {
    return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z};
}
struct RoughQuat {
    float x, y, z, w;
};
FV_TRIGGER_DISTANCE_HD inline RoughVec Rotate(RoughQuat q, RoughVec v) {
    const RoughVec axis{q.x, q.y, q.z};
    const RoughVec t = Cross(axis, v) * 2.0f;
    return v + t * q.w + Cross(axis, t);
}

struct RoughShape {
    RoughVec center;
    RoughVec axes[3];   // each over its radius: into the unit sphere's space
    RoughVec radii;
    float longest;
};
FV_TRIGGER_DISTANCE_HD inline RoughShape MakeRoughShape(
        RoughVec center, RoughVec axisX, RoughVec axisY, RoughVec axisZ, RoughVec radii) {
    const float longest = radii.x > radii.y ? radii.x : radii.y;
    return {center, {axisX * (1.0f / radii.x), axisY * (1.0f / radii.y), axisZ * (1.0f / radii.z)}, radii,
            longest > radii.z ? longest : radii.z};
}

// From a shape's centre to the box around a triangle, squared.
FV_TRIGGER_DISTANCE_HD inline float RoughBoxSquare(RoughVec low, RoughVec high, RoughVec p) {
    const auto beyond = [](float before, float after) {
        const float more = before > after ? before : after;
        return more > 0.0f ? more : 0.0f;
    };
    const float x = beyond(low.x - p.x, p.x - high.x);
    const float y = beyond(low.y - p.y, p.y - high.y);
    const float z = beyond(low.z - p.z, p.z - high.z);
    return x * x + y * y + z * z;
}

// What a way taken in floats between boxes and places of the car may be off by:
// a place is within 2^-13 m on any map, and each step rounds by 2^-24 of the way.
inline constexpr float kRoughShare = 1.000004f, kRoughMetres = 0.002f;

struct RoughBox {
    RoughVec low, high;
};

// Which shapes may be as near to a box as `most`: as asking RoughBoxSquare for
// each, but four at a time where the processor does it. Never leaves out one
// that is (the caller asks again for those it names).
#if (defined(__SSE2__) || defined(_M_X64)) && !defined(__CUDACC__) && !defined(__HIPCC__)
inline constexpr bool kRoughShapeLanes = true;
struct RoughShapeLanes {
    static constexpr std::uint32_t Most = 16u;
    float x[Most], y[Most], z[Most], longest[Most];
    std::uint32_t count = 0u;
    void Add(const RoughShape &shape) {
        x[count] = shape.center.x, y[count] = shape.center.y, z[count] = shape.center.z;
        longest[count++] = shape.longest;
    }
    void Close() {   // (whole fours)
        for (std::uint32_t s = count; s % 4u != 0u; ++s) x[s] = y[s] = z[s] = longest[s] = 0.0f;
    }
    std::uint32_t Near(RoughVec low, RoughVec high, float most) const {
        const auto beyond = [](const float *at, float before, float after) {
            const __m128 p = _mm_loadu_ps(at);
            const __m128 more = _mm_max_ps(_mm_sub_ps(_mm_set1_ps(before), p), _mm_sub_ps(p, _mm_set1_ps(after)));
            const __m128 way = _mm_max_ps(more, _mm_setzero_ps());
            return _mm_mul_ps(way, way);
        };
        std::uint32_t near = 0u;
        for (std::uint32_t s = 0u; s < count; s += 4u) {
            const __m128 square = _mm_add_ps(_mm_add_ps(beyond(x + s, low.x, high.x), beyond(y + s, low.y, high.y)),
                                             beyond(z + s, low.z, high.z));
            const __m128 within = _mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_set1_ps(most), _mm_loadu_ps(longest + s)),
                                                        _mm_set1_ps(kRoughShare)), _mm_set1_ps(kRoughMetres));
            const __m128 far = _mm_and_ps(_mm_cmpgt_ps(within, _mm_setzero_ps()), _mm_cmpgt_ps(square, _mm_mul_ps(within, within)));
            near |= (static_cast<std::uint32_t>(_mm_movemask_ps(far)) ^ 15u) << s;
        }
        return near;
    }
};
// The box around a triangle, from `way`.
inline RoughBox BoxOfTriangle(const float *corners, RoughVec way) {
    const auto corner = [&](int c) {
        const float *const at = corners + 3 * c;
        return _mm_movelh_ps(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(at))), _mm_load_ss(at + 2));
    };
    const __m128 from = _mm_setr_ps(way.x, way.y, way.z, 0.0f);
    const __m128 a = _mm_sub_ps(corner(0), from), b = _mm_sub_ps(corner(1), from), c = _mm_sub_ps(corner(2), from);
    float low[4], high[4];
    _mm_storeu_ps(low, _mm_min_ps(_mm_min_ps(a, b), c));
    _mm_storeu_ps(high, _mm_max_ps(_mm_max_ps(a, b), c));
    return {{low[0], low[1], low[2]}, {high[0], high[1], high[2]}};
}
#else
inline constexpr bool kRoughShapeLanes = false;
FV_TRIGGER_DISTANCE_HD inline RoughBox BoxOfTriangle(const float *corners, RoughVec way) {
    const RoughVec a = RoughVec{corners[0], corners[1], corners[2]} - way;
    const RoughVec b = RoughVec{corners[3], corners[4], corners[5]} - way;
    const RoughVec c = RoughVec{corners[6], corners[7], corners[8]} - way;
    return {Lowest(Lowest(a, b), c), Highest(Highest(a, b), c)};
}
struct RoughShapeLanes {
    static constexpr std::uint32_t Most = ~0u;
    FV_TRIGGER_DISTANCE_HD void Add(const RoughShape &) {}
    FV_TRIGGER_DISTANCE_HD void Close() {}
    FV_TRIGGER_DISTANCE_HD std::uint32_t Near(RoughVec, RoughVec, float) const { return ~0u; }
};
#endif

struct RoughDistance {
    float metres;   // as Measure's
    float error;    // no farther off than this
    bool isBehind;  // Measure answers the largest double, for sure
    bool isInFront; // it does not, for sure
};

// The closest point of the triangle comes from its edges and, if it lies
// there, from the foot of the perpendicular: unlike the quotients of
// ClosestToOrigin, of which small triangles far away leave nothing in floats,
// all of these are off by a few roundings of the way to the triangle.
FV_TRIGGER_DISTANCE_HD inline RoughDistance MeasureRoughly(
        const RoughShape &shape, RoughVec cornerA, RoughVec cornerB, RoughVec cornerC) {
    const auto into = [&](RoughVec corner) {
        const RoughVec from = corner - shape.center;
        return RoughVec{Dot(shape.axes[0], from), Dot(shape.axes[1], from), Dot(shape.axes[2], from)};
    };
    const RoughVec a = into(cornerA), b = into(cornerB), c = into(cornerC);
    const RoughVec ab = b - a, bc = c - b, ca = a - c;
    const float abSquare = Dot(ab, ab), bcSquare = Dot(bc, bc), caSquare = Dot(ca, ca);
    const float aSquare = Dot(a, a);
    float reach = aSquare;
    const float bSquare = Dot(b, b), cSquare = Dot(c, c);
    reach = reach > bSquare ? reach : bSquare;
    reach = sqrtf(reach > cSquare ? reach : cSquare) + 16.0f;

    RoughDistance result{};
    const RoughVec normal = Cross(ca, ab);   // (b - a) x (c - a)
    const float side = Dot(a, normal);
    const float abLength = sqrtf(abSquare), caLength = sqrtf(caSquare);
    const float sideError = 2.0e-6f * reach * (abLength * caLength + reach * (abLength + caLength));
    result.isBehind = side > sideError;
    result.isInFront = side < -sideError;
    // Of a triangle whose corners lie on a line, but for roundings, Measure
    // answers what these make of it: nothing is known of that here.
    const float normalSquare = Dot(normal, normal);
    const float longestSquare = abSquare + bcSquare + caSquare;
    if (result.isBehind) return result;
    // A side that looks this way has its closest point anywhere on it, at much
    // the same distance to the sphere; but in metres it is another one, as the
    // radii differ. So a tilt by the roundings counts with the whole way.
    const float along = 8.0e-7f * reach * reach * sqrtf(longestSquare / normalSquare);
    const float size = sqrtf(longestSquare);
    result.error = 2.0e-3f + shape.longest * (3.0e-5f * reach + (along < size ? along : size));
    if (!(normalSquare > 1.0e-10f * reach * reach * longestSquare)) {
        result.isInFront = result.isBehind = false;
        result.error = FLT_MAX;
    }

    RoughVec closest = a;
    float least = FLT_MAX;
    const auto look = [&](RoughVec from, RoughVec edge, float edgeSquare) {
        const float part = edgeSquare > 0.0f ? -Dot(from, edge) / edgeSquare : 0.0f;
        const bool isWithin = part > 0.0f && part < 1.0f;
        const RoughVec point = isWithin ? from + edge * part : part > 0.0f ? from + edge : from;
        // Next to a corner a point of the edge is as near as the corner, but
        // for roundings. If there is one, it is the nearer.
        const float square = Dot(point, point) * (isWithin ? 1.0f - 6.0e-7f : 1.0f);
        if (square < least) {
            closest = point;
            least = square;
        }
    };
    look(a, ab, abSquare);
    look(b, bc, bcSquare);
    look(c, ca, caSquare);
    if (normalSquare > 0.0f) {
        const RoughVec foot = normal * (side / normalSquare);
        if (Dot(Cross(ab, foot - a), normal) >= 0.0f && Dot(Cross(bc, foot - b), normal) >= 0.0f &&
            Dot(Cross(ca, foot - c), normal) >= 0.0f) {
            closest = foot;
        }
    }
    const float length = sqrtf(Dot(closest, closest));
    // Inside the sphere any way out will do: Measure's is below 0, too.
    const float share = length > 1.0e-6f ? 1.0f - 1.0f / length : -1.0f;
    const RoughVec gap{closest.x * share * shape.radii.x, closest.y * share * shape.radii.y,
                       closest.z * share * shape.radii.z};
    const float metres = sqrtf(Dot(gap, gap));
    result.metres = length > 1.0f ? metres : -metres;
    return result;
}

// The same once more in twice as long numbers (a float and what it leaves over),
// for the pairs that MeasureRoughly cannot tell apart: far away it is some
// centimetres off, and a card for games makes a dozen steps with these in the time
// of one with doubles.
struct Fine {
    float high = 0.0f, low = 0.0f;
};
FV_TRIGGER_DISTANCE_HD inline float FineProduct(float a, float b) {   // (never made one step with what follows it)
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    return a * b;
#endif
}
FV_TRIGGER_DISTANCE_HD inline Fine FineOf(double a) {
    const float high = static_cast<float>(a);
    return {high, static_cast<float>(a - static_cast<double>(high))};
}
FV_TRIGGER_DISTANCE_HD inline Fine Whole(float larger, float smaller) {
    const float sum = larger + smaller;
    return {sum, smaller - (sum - larger)};
}
FV_TRIGGER_DISTANCE_HD inline Fine operator-(Fine a) { return {-a.high, -a.low}; }
FV_TRIGGER_DISTANCE_HD inline Fine operator+(Fine a, Fine b) {
    const auto add = [](float l, float r) -> Fine {
        const float sum = l + r, part = sum - l;
        return {sum, (l - (sum - part)) + (r - part)};
    };
    const Fine highs = add(a.high, b.high), lows = add(a.low, b.low);
    const Fine once = Whole(highs.high, highs.low + lows.high);
    return Whole(once.high, once.low + lows.low);
}
FV_TRIGGER_DISTANCE_HD inline Fine operator-(Fine a, Fine b) { return a + -b; }
FV_TRIGGER_DISTANCE_HD inline Fine operator*(Fine a, Fine b) {
    const float product = FineProduct(a.high, b.high);
    const float rest = fmaf(a.high, b.high, -product);
    return Whole(product, rest + (FineProduct(a.high, b.low) + FineProduct(a.low, b.high)));
}
FV_TRIGGER_DISTANCE_HD inline Fine operator/(Fine a, Fine b) {
    const float first = a.high / b.high;
    const Fine left = a - b * Fine{first, 0.0f};
    const float second = left.high / b.high;
    const Fine least = left - b * Fine{second, 0.0f};
    const Fine sum = Whole(first, second);
    return Whole(sum.high, sum.low + least.high / b.high);
}
FV_TRIGGER_DISTANCE_HD inline bool operator<(Fine a, Fine b) { return a.high < b.high || (a.high == b.high && a.low < b.low); }
FV_TRIGGER_DISTANCE_HD inline Fine Root(Fine a) {
    if (!(a.high > 0.0f)) return {};
    const float root = sqrtf(a.high);
    const Fine left = a - Fine{root, 0.0f} * Fine{root, 0.0f};
    const Fine once = Whole(root, left.high / (2.0f * root));
    const Fine rest = a - once * once;
    return once + Fine{rest.high / (2.0f * root), 0.0f};
}
struct FineVec {
    Fine x, y, z;
};
FV_TRIGGER_DISTANCE_HD inline FineVec FineOf(Vec a) { return {FineOf(a.x), FineOf(a.y), FineOf(a.z)}; }
FV_TRIGGER_DISTANCE_HD inline FineVec operator+(FineVec a, FineVec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FV_TRIGGER_DISTANCE_HD inline FineVec operator-(FineVec a, FineVec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FV_TRIGGER_DISTANCE_HD inline FineVec operator*(FineVec a, Fine s) { return {a.x * s, a.y * s, a.z * s}; }
FV_TRIGGER_DISTANCE_HD inline Fine Dot(FineVec a, FineVec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FV_TRIGGER_DISTANCE_HD inline FineVec Cross(FineVec a, FineVec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
struct FineQuat {
    Fine x, y, z, w;
};
FV_TRIGGER_DISTANCE_HD inline FineQuat Multiply(FineQuat a, FineQuat b) {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
FV_TRIGGER_DISTANCE_HD inline FineVec Rotate(FineQuat q, FineVec v) {
    const FineVec axis{q.x, q.y, q.z};
    const FineVec half = Cross(axis, v), t = half + half;
    return v + t * q.w + Cross(axis, t);
}
struct FineShape {   // BodyPose's and WheelPose's, from the car's place
    FineVec center;
    FineVec axes[3];   // each over its radius
    FineVec radii;
    float longest;
};
// axes: the shape's own on the car, of a shape that turns with the body the columns of its turn.
FV_TRIGGER_DISTANCE_HD inline FineShape MakeFineShape(FineVec center, FineVec axisX, FineVec axisY, FineVec axisZ, Vec radii) {
    FineShape shape{center, {}, FineOf(radii), 0.0f};
    shape.axes[0] = axisX * (Fine{1.0f, 0.0f} / shape.radii.x);
    shape.axes[1] = axisY * (Fine{1.0f, 0.0f} / shape.radii.y);
    shape.axes[2] = axisZ * (Fine{1.0f, 0.0f} / shape.radii.z);
    const float longest = shape.radii.x.high > shape.radii.y.high ? shape.radii.x.high : shape.radii.y.high;
    shape.longest = longest > shape.radii.z.high ? longest : shape.radii.z.high;
    return shape;
}
FV_TRIGGER_DISTANCE_HD inline FineShape FineBodyShape(FineQuat rotation, Vec localCenter, Quat localRotation, Vec radii) {
    const FineQuat world = Multiply(rotation, {FineOf(localRotation.x), FineOf(localRotation.y), FineOf(localRotation.z), FineOf(localRotation.w)});
    const Fine one{1.0f, 0.0f};
    return MakeFineShape(Rotate(rotation, FineOf(localCenter)), Rotate(world, {one, {}, {}}), Rotate(world, {{}, one, {}}),
                         Rotate(world, {{}, {}, one}), radii);
}
FV_TRIGGER_DISTANCE_HD inline FineShape FineWheelShape(FineQuat rotation, Vec localCenter, Vec axisX, Vec axisY, Vec axisZ, Vec radii) {
    return MakeFineShape(Rotate(rotation, FineOf(localCenter)), Rotate(rotation, FineOf(axisX)), Rotate(rotation, FineOf(axisY)),
                         Rotate(rotation, FineOf(axisZ)), radii);
}
struct FineDistance {
    Fine metres;
    float error;
    bool isBehind, isInFront;
};
// MeasureRoughly, a quarter of a million times closer: each of its steps rounds by 2^-44 at the most.
FV_TRIGGER_DISTANCE_HD inline FineDistance MeasureFinely(const FineShape &shape, FineVec cornerA, FineVec cornerB, FineVec cornerC) {
    constexpr float Finer = 1.0f / 262144.0f;
    const auto into = [&](FineVec corner) {
        const FineVec from = corner - shape.center;
        return FineVec{Dot(shape.axes[0], from), Dot(shape.axes[1], from), Dot(shape.axes[2], from)};
    };
    const FineVec a = into(cornerA), b = into(cornerB), c = into(cornerC);
    const FineVec ab = b - a, bc = c - b, ca = a - c;
    const Fine abSquare = Dot(ab, ab), bcSquare = Dot(bc, bc), caSquare = Dot(ca, ca);
    float reach = Dot(a, a).high;
    const float bSquare = Dot(b, b).high, cSquare = Dot(c, c).high;
    reach = reach > bSquare ? reach : bSquare;
    reach = sqrtf(reach > cSquare ? reach : cSquare) + 16.0f;

    FineDistance result{};
    const FineVec normal = Cross(ca, ab);
    const Fine side = Dot(a, normal);
    const float abLength = sqrtf(abSquare.high), caLength = sqrtf(caSquare.high);
    const float sideError = Finer * 2.0e-6f * reach * (abLength * caLength + reach * (abLength + caLength));
    result.isBehind = side.high > sideError;
    result.isInFront = side.high < -sideError;
    if (result.isBehind) return result;
    const Fine normalSquare = Dot(normal, normal);
    const float longestSquare = abSquare.high + bcSquare.high + caSquare.high;
    const float along = Finer * 8.0e-7f * reach * reach * sqrtf(longestSquare / normalSquare.high);
    const float size = sqrtf(longestSquare);
    result.error = 1.0e-7f + shape.longest * (Finer * 3.0e-5f * reach + (along < size ? along : size));
    if (!(normalSquare.high > 1.0e-10f * reach * reach * longestSquare)) {
        result.isInFront = result.isBehind = false;
        result.error = FLT_MAX;
        return result;
    }

    FineVec closest = a;
    Fine least{FLT_MAX, 0.0f};
    const auto look = [&](FineVec from, FineVec edge, Fine edgeSquare) {
        const Fine part = edgeSquare.high > 0.0f ? -Dot(from, edge) / edgeSquare : Fine{};
        const bool isWithin = part.high > 0.0f && part < Fine{1.0f, 0.0f};
        const FineVec point = isWithin ? from + edge * part : part.high > 0.0f ? from + edge : from;
        Fine square = Dot(point, point);
        if (isWithin) square = square - Fine{square.high * (Finer * 6.0e-7f), 0.0f};
        if (square < least) {
            closest = point;
            least = square;
        }
    };
    look(a, ab, abSquare);
    look(b, bc, bcSquare);
    look(c, ca, caSquare);
    const FineVec foot = normal * (side / normalSquare);
    if (Dot(Cross(ab, foot - a), normal).high >= 0.0f && Dot(Cross(bc, foot - b), normal).high >= 0.0f &&
        Dot(Cross(ca, foot - c), normal).high >= 0.0f) {
        closest = foot;
    }
    const Fine length = Root(Dot(closest, closest));
    const Fine share = length.high > 1.0e-6f ? Fine{1.0f, 0.0f} - Fine{1.0f, 0.0f} / length : Fine{-1.0f, 0.0f};
    const FineVec gap{closest.x * share * shape.radii.x, closest.y * share * shape.radii.y, closest.z * share * shape.radii.z};
    const Fine metres = Root(Dot(gap, gap));
    result.metres = length.high > 1.0f ? metres : -metres;
    return result;
}

}  // namespace forevervalidator::experimental::car_trigger_distance

#undef FV_TRIGGER_DISTANCE_HD
