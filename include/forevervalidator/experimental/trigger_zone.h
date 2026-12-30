#ifndef FOREVERVALIDATOR_EXPERIMENTAL_TRIGGER_ZONE_H
#define FOREVERVALIDATOR_EXPERIMENTAL_TRIGGER_ZONE_H

// A box or a drawn shape inside a program (ForeverTAS's entry_time(box1),
// entry_speed(shape1) and a Custom target's distance to a shape): the same
// code on the host and on the device.
//
// The first instruction that names a zone in a program (TriggerEntryTime,
// TriggerEntrySpeed or TriggerDistance, its value 0) says which kind of zone it
// is in x and how many corners it has in y; the z ConstantVector instructions
// right after it are the zone's numbers, which the interpreters skip. A later
// one that names the same zone has no numbers of its own (z = 0): its value is
// how many instructions back that first one is. The numbers:
//   box:   its lowest corner, its highest corner
//   shape: its origin, (its depth, 0, 0), then its corners in its plane from
//          the origin, two numbers each, packed three numbers to an instruction
//   turned box: its lowest and its highest corner from its center along its own
//          axes, its center, then its x, y and z axes (unit vectors)

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_TRIGGER_ZONE_HD __host__ __device__
#else
#define FV_TRIGGER_ZONE_HD
#endif

namespace forevervalidator::experimental::trigger_zone {

inline constexpr std::uint32_t kBox = 0u;
// A shape in the xy, xz or yz plane: kShape plus 0, 1 or 2.
inline constexpr std::uint32_t kShape = 1u;
inline constexpr std::uint32_t kTurnedBox = 4u;
inline constexpr std::uint32_t kMaximumCorners = 256u;
// The ticks a program is judged on.
inline constexpr double kTickMs = 10.0;

FV_TRIGGER_ZONE_HD constexpr std::uint32_t DataInstructions(std::uint32_t kind, std::uint32_t corners) {
    return kind == kBox ? 2u : kind == kTurnedBox ? 6u : 2u + (2u * corners + 2u) / 3u;
}

struct Point {
    double x, y, z;
};

// The instruction that has the numbers of `use`'s zone: the `zone` of the
// functions below.
template<class Instruction>
FV_TRIGGER_ZONE_HD inline const Instruction *Zone(const Instruction *use) {
    return use - static_cast<std::uint32_t>(use->value);
}

namespace detail {

// A point as a shape sees it: along its plane from its origin, and along the
// plane's normal.
struct Flat {
    double u, v, normal;
};

template<class Instruction>
FV_TRIGGER_ZONE_HD inline Flat Project(const Instruction *zone, Point p) {
    const Instruction &origin = zone[1];
    const double x = p.x - origin.x, y = p.y - origin.y, z = p.z - origin.z;
    const std::uint32_t plane = static_cast<std::uint32_t>(zone->x) - kShape;
    if (plane == 0u) return {x, y, z};
    if (plane == 1u) return {x, z, y};
    return {y, z, x};
}

struct Corner {
    double u, v;
};

template<class Instruction>
FV_TRIGGER_ZONE_HD inline double Number(const Instruction *zone, std::uint32_t index) {
    const Instruction &row = zone[3u + index / 3u];
    const std::uint32_t place = index % 3u;
    return place == 0u ? row.x : place == 1u ? row.y : row.z;
}

template<class Instruction>
FV_TRIGGER_ZONE_HD inline Corner CornerAt(const Instruction *zone, std::uint32_t index) {
    return {Number(zone, 2u * index), Number(zone, 2u * index + 1u)};
}

FV_TRIGGER_ZONE_HD inline double Smaller(double a, double b) { return b < a ? b : a; }
FV_TRIGGER_ZONE_HD inline double Larger(double a, double b) { return b > a ? b : a; }

template<class Instruction>
FV_TRIGGER_ZONE_HD inline bool InPolygon(const Instruction *zone, double u, double v) {
    const std::uint32_t corners = static_cast<std::uint32_t>(zone->y);
    bool inside = false;
    Corner a = CornerAt(zone, corners - 1u);
    for (std::uint32_t i = 0u; i < corners; ++i) {
        const Corner b = CornerAt(zone, i);
        const double cross = (u - a.u) * (b.v - a.v) - (v - a.v) * (b.u - a.u);
        if (fabs(cross) <= 1e-9 && u >= Smaller(a.u, b.u) - 1e-9 && u <= Larger(a.u, b.u) + 1e-9 &&
            v >= Smaller(a.v, b.v) - 1e-9 && v <= Larger(a.v, b.v) + 1e-9) return true;
        if ((a.v > v) != (b.v > v)) {
            const double crossing = (b.u - a.u) * (v - a.v) / (b.v - a.v) + a.u;
            if (u < crossing) inside = !inside;
        }
        a = b;
    }
    return inside;
}

FV_TRIGGER_ZONE_HD inline double AxisGap(double value, double minimum, double maximum) {
    if (value < minimum) return minimum - value;
    if (value > maximum) return value - maximum;
    return 0.0;
}

FV_TRIGGER_ZONE_HD inline double EdgeDistanceSquared(double u, double v, Corner a, Corner b) {
    const double eu = b.u - a.u, ev = b.v - a.v;
    const double lengthSquared = eu * eu + ev * ev;
    double along = lengthSquared > 0.0 ? ((u - a.u) * eu + (v - a.v) * ev) / lengthSquared : 0.0;
    if (along < 0.0) along = 0.0;
    else if (along > 1.0) along = 1.0;
    const double du = u - (a.u + eu * along), dv = v - (a.v + ev * along);
    return du * du + dv * dv;
}

FV_TRIGGER_ZONE_HD inline Point Between(Point from, Point to, double fraction) {
    return {from.x + (to.x - from.x) * fraction, from.y + (to.y - from.y) * fraction,
            from.z + (to.z - from.z) * fraction};
}

// A point as a box sees it: along a turned one's own axes from its center.
template<class Instruction>
FV_TRIGGER_ZONE_HD inline Point InBox(const Instruction *zone, Point p) {
    if (zone->x != static_cast<double>(kTurnedBox)) return p;
    const double x = p.x - zone[3].x, y = p.y - zone[3].y, z = p.z - zone[3].z;
    return {(x * zone[4].x + y * zone[4].y) + z * zone[4].z, (x * zone[5].x + y * zone[5].y) + z * zone[5].z,
            (x * zone[6].x + y * zone[6].y) + z * zone[6].z};
}

template<class Instruction>
FV_TRIGGER_ZONE_HD inline bool IsBox(const Instruction *zone) {
    return zone->x == static_cast<double>(kBox) || zone->x == static_cast<double>(kTurnedBox);
}

FV_TRIGGER_ZONE_HD inline double Along(Point p, int axis) { return axis == 0 ? p.x : axis == 1 ? p.y : p.z; }

// Where the step from `from` first meets the box (`from` is outside it).
template<class Instruction>
FV_TRIGGER_ZONE_HD inline bool BoxEntry(const Instruction *zone, Point from, Point to, double *fraction) {
    const Point minimum{zone[1].x, zone[1].y, zone[1].z}, maximum{zone[2].x, zone[2].y, zone[2].z};
    double enter = 0.0, leave = 1.0;
    for (int axis = 0; axis < 3; ++axis) {
        const double start = Along(from, axis), end = Along(to, axis);
        const double low = Along(minimum, axis), high = Along(maximum, axis);
        if (Larger(start, end) < low || Smaller(start, end) > high) return false;
        const double step = end - start;
        if (fabs(step) <= 1e-12) {
            if (start < low || start > high) return false;
            continue;
        }
        const double first = (low - start) / step, second = (high - start) / step;
        enter = Larger(enter, Smaller(first, second));
        leave = Smaller(leave, Larger(first, second));
        if (enter > leave) return false;
    }
    *fraction = enter;
    return true;
}

// The next place after `after` where the step crosses one of the shape's
// planes or edges, its end included; above 1 when there is none.
template<class Instruction>
FV_TRIGGER_ZONE_HD inline double NextCrossing(const Instruction *zone, Flat a, Flat b, double after) {
    double next = 1.0 - after > 1e-9 ? 1.0 : 2.0;
    const double depth = zone[2].x;
    const double normalStep = b.normal - a.normal;
    if (fabs(normalStep) > 1e-12) {
        for (int side = 0; side < 2; ++side) {
            double at = ((side == 0 ? 0.0 : depth) - a.normal) / normalStep;
            if (at < -1e-9 || at > 1.0 + 1e-9) continue;
            at = Smaller(1.0, Larger(0.0, at));
            if (at - after > 1e-9 && at < next) next = at;
        }
    }
    const double pathU = b.u - a.u, pathV = b.v - a.v;
    const std::uint32_t corners = static_cast<std::uint32_t>(zone->y);
    Corner start = CornerAt(zone, corners - 1u);
    for (std::uint32_t i = 0u; i < corners; ++i) {
        const Corner end = CornerAt(zone, i);
        const double edgeU = end.u - start.u, edgeV = end.v - start.v;
        const double denominator = pathU * edgeV - pathV * edgeU;
        const double offsetU = start.u - a.u, offsetV = start.v - a.v;
        start = end;
        if (fabs(denominator) <= 1e-12) continue;
        const double onEdge = (offsetU * pathV - offsetV * pathU) / denominator;
        if (onEdge < -1e-9 || onEdge > 1.0 + 1e-9) continue;
        double at = (offsetU * edgeV - offsetV * edgeU) / denominator;
        if (at < -1e-9 || at > 1.0 + 1e-9) continue;
        at = Smaller(1.0, Larger(0.0, at));
        if (at - after > 1e-9 && at < next) next = at;
    }
    return next;
}

}  // namespace detail

template<class Instruction>
FV_TRIGGER_ZONE_HD inline bool Contains(const Instruction *zone, Point p) {
    if (detail::IsBox(zone)) {
        p = detail::InBox(zone, p);
        return p.x >= zone[1].x && p.x <= zone[2].x && p.y >= zone[1].y && p.y <= zone[2].y &&
               p.z >= zone[1].z && p.z <= zone[2].z;
    }
    const detail::Flat flat = detail::Project(zone, p);
    return flat.normal >= 0.0 && flat.normal <= zone[2].x && detail::InPolygon(zone, flat.u, flat.v);
}

// How far the point is from the zone, 0 inside it.
template<class Instruction>
FV_TRIGGER_ZONE_HD inline double Distance(const Instruction *zone, Point p) {
    using namespace detail;
    if (IsBox(zone)) {
        p = InBox(zone, p);
        const double dx = AxisGap(p.x, zone[1].x, zone[2].x);
        const double dy = AxisGap(p.y, zone[1].y, zone[2].y);
        const double dz = AxisGap(p.z, zone[1].z, zone[2].z);
        return sqrt((dx * dx + dy * dy) + dz * dz);
    }
    const Flat flat = Project(zone, p);
    const double depthGap = AxisGap(flat.normal, 0.0, zone[2].x);
    if (InPolygon(zone, flat.u, flat.v)) return depthGap;
    const std::uint32_t corners = static_cast<std::uint32_t>(zone->y);
    double nearest = 1e300;
    Corner a = CornerAt(zone, corners - 1u);
    for (std::uint32_t i = 0u; i < corners; ++i) {
        const Corner b = CornerAt(zone, i);
        nearest = Smaller(nearest, EdgeDistanceSquared(flat.u, flat.v, a, b));
        a = b;
    }
    return sqrt(nearest + depthGap * depthGap);
}

// Whether a step from `from` to `to` enters the zone: `from` is outside it,
// and the straight line to `to` meets it. *fraction says where on that line.
template<class Instruction>
FV_TRIGGER_ZONE_HD inline bool Enters(const Instruction *zone, Point from, Point to, double *fraction) {
    using namespace detail;
    if (Contains(zone, from)) return false;
    if (IsBox(zone)) return BoxEntry(zone, InBox(zone, from), InBox(zone, to), fraction);
    const Flat a = Project(zone, from), b = Project(zone, to);
    if (Larger(a.normal, b.normal) < 0.0 || Smaller(a.normal, b.normal) > zone[2].x) return false;
    // (most ticks are nowhere near it)
    const std::uint32_t corners = static_cast<std::uint32_t>(zone->y);
    Corner low = CornerAt(zone, 0u), high = low;
    for (std::uint32_t i = 1u; i < corners; ++i) {
        const Corner corner = CornerAt(zone, i);
        low = {Smaller(low.u, corner.u), Smaller(low.v, corner.v)};
        high = {Larger(high.u, corner.u), Larger(high.v, corner.v)};
    }
    if (Larger(a.u, b.u) < low.u - 1e-6 || Smaller(a.u, b.u) > high.u + 1e-6 ||
        Larger(a.v, b.v) < low.v - 1e-6 || Smaller(a.v, b.v) > high.v + 1e-6) return false;
    // From one crossing of the shape's surface to the next: it is entered at
    // the first one that is on it, or that the stretch after it is inside.
    double at = 0.0;
    for (;;) {
        if (Contains(zone, Between(from, to, at))) break;
        const double next = NextCrossing(zone, a, b, at);
        if (next > 1.0) return false;
        if (Contains(zone, Between(from, to, (at + next) * 0.5))) break;
        at = next;
    }
    *fraction = at;
    return true;
}

// (host) Whether a program's uses of zones are whole: each has the numbers its
// kind needs, or points back to one that does, all within these `count`
// instructions. The functions above read them without checking.
template<class Instruction, class IsUse, class IsNumbers>
bool Whole(const Instruction *instructions, std::uint32_t count, const IsUse &isUse, const IsNumbers &isNumbers) {
    for (std::uint32_t i = 0u; i < count; ++i) {
        const Instruction &use = instructions[i];
        if (!isUse(use)) continue;
        const std::uint32_t back = static_cast<std::uint32_t>(use.value);
        if (back != 0u) {
            if (use.z != 0.0 || back > i || !isUse(instructions[i - back]) ||
                static_cast<std::uint32_t>(instructions[i - back].value) != 0u) return false;
            continue;
        }
        const bool box = (use.x == static_cast<double>(kBox) || use.x == static_cast<double>(kTurnedBox)) && use.y == 0.0;
        const bool shape = (use.x == kShape || use.x == kShape + 1u || use.x == kShape + 2u) && use.y >= 3.0 &&
                use.y <= kMaximumCorners && use.y == static_cast<double>(static_cast<std::uint32_t>(use.y));
        if (!box && !shape) return false;
        const std::uint32_t data = DataInstructions(static_cast<std::uint32_t>(use.x), static_cast<std::uint32_t>(use.y));
        if (use.z != data || data > count - i - 1u) return false;
        for (std::uint32_t row = i + 1u; row <= i + data; ++row) {
            const Instruction &numbers = instructions[row];
            if (!isNumbers(numbers) || !std::isfinite(numbers.x) || !std::isfinite(numbers.y) ||
                !std::isfinite(numbers.z)) return false;
        }
        i += data;
    }
    return true;
}

// Race seconds at `fraction` of the tick that ends at raceTimeMs.
FV_TRIGGER_ZONE_HD inline double EntrySeconds(double raceTimeMs, double fraction) {
    return ((raceTimeMs - kTickMs) + fraction * kTickMs) / 1000.0;
}

// The speed (m/s) at `fraction` between the tick before's velocity and this one's.
FV_TRIGGER_ZONE_HD inline double EntrySpeed(Point before, Point now, double fraction) {
    const Point velocity = detail::Between(before, now, fraction);
    return sqrt((velocity.x * velocity.x + velocity.y * velocity.y) + velocity.z * velocity.z);
}

}  // namespace forevervalidator::experimental::trigger_zone

#undef FV_TRIGGER_ZONE_HD
#endif
