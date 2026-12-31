// Twin GPU engine: the Distance target's measurement (tw_gpu_judge.cuh, inside tw::gpu::fvjudge after FV's extracted code) with
// FV's numbers and a fraction of its double arithmetic, which cards for games run at 1/32 or 1/64 of their speed.
// FV measures, near a trigger, every triangle against every shape of the car (~200 double operations each). Here single
// precision first tells, from below and with room for its own errors, how near each pair can be; only pairs that can still be
// nearer than `cutoff` (what would change nothing) and than the nearest so far are measured, by FV's own functions.
// Why the bound holds. A shape is an ellipsoid (centre c, radii r, the largest R), FV's distance between it and a triangle is
//   1e300                    behind the triangle's plane,
//   |q o r| (1 - 1/|q|)      with q the point of the triangle nearest in the shape's unit-sphere space, |q| > 1,
//   -(1 - |q|) |q o r| / |q| (at least -(1 - |q|) R) for |q| <= 1.
// The point of space that q stands for lies on the triangle at |q o r| <= |q| R from c, and |q o r| >= dist(c, triangle), so the
// first is at least dist - R and the second too. dist(c, triangle) is at least the distance to its plane and to its box.
#ifndef TW_GPU_DISTANCE_CUH
#define TW_GPU_DISTANCE_CUH

// 0: FV's measurement of every pair, every tick
#ifndef TW_GPU_FAST_DISTANCE
#define TW_GPU_FAST_DISTANCE 1
#endif

struct DistanceTriangle {   // relative to its trigger's origin
    float n[3], d;          // the plane: unit normal (0: too thin a triangle), offset
    float lo[3], hi[3];
};
struct DistanceTrigger {
    double origin[3];           // its box's middle
    float lo[3], hi[3];         // from there
    float room;                 // the bounds' room for rounding, m
    std::int32_t slot;          // -1: a finish
    std::uint32_t first, count; // its triangles, here
    std::uint32_t trigger;      // the evaluator's
};
struct DistanceGroup {   // triggers near each other (TriggerGroups)
    float lo[3], hi[3], room;
    std::uint32_t first, count;
};
// Made once per evaluator (BuildDistanceFast), for triggers and shapes that stay as they are. The triggers, their groups and
// their triangles follow it.
struct DistanceFast {
    std::uint32_t triggers, shapes, anySlot, groups;
    float reach;                                             // no shape reaches farther from the car's place (nor FV's radius)
    float shape[CudaSearchMaximumDistanceShapes][4];         // centre, largest radius
    std::uint32_t unused;

    __host__ __device__ const DistanceTrigger *Triggers() const { return reinterpret_cast<const DistanceTrigger *>(this + 1); }
    __host__ __device__ const DistanceGroup *Groups() const { return reinterpret_cast<const DistanceGroup *>(Triggers() + triggers); }
    __host__ __device__ const DistanceTriangle *Triangles() const {
        return reinterpret_cast<const DistanceTriangle *>(Groups() + groups);
    }
};
static_assert(sizeof(DistanceFast) % alignof(DistanceTrigger) == 0u);

// Empty: something this bound was not made for (a trigger that moves, a triangle of two triggers, odd shapes): FV's measurement.
__host__ inline std::vector<unsigned char> BuildDistanceFast(const CudaSearchEvaluatorConfiguration &e) {
    DistanceFast f{};
    if (TW_GPU_FAST_DISTANCE == 0 || e.kind != CudaSearchEvaluatorKind::Distance || e.aroundWalls != nullptr || e.distanceTriggerCount == 0u ||
        e.distanceShapeCount == 0u ||
        e.distanceShapeCount > CudaSearchMaximumDistanceShapes) {
        return {};
    }
    const auto finite = [](double v) { return v > -1e6 && v < 1e6; };
    f.triggers = e.distanceTriggerCount;
    f.shapes = e.distanceShapeCount;
    f.anySlot = e.values[0] == 0.0 && e.values[3] < 0.0 ? 1u : 0u;
    if (!finite(e.values[6]) || e.values[6] < 0.0) return {};
    double reach = e.values[6];
    for (std::uint32_t s = 0u; s < f.shapes; ++s) {
        const double *p = e.distanceShapes[s];
        for (int k = 0; k < 10; ++k)
            if (!finite(p[k])) return {};
        const double norm = p[3] * p[3] + p[4] * p[4] + p[5] * p[5] + p[6] * p[6];
        if (norm < 1.0 - 1e-5 || norm > 1.0 + 1e-5 || p[7] < 1e-3 || p[8] < 1e-3 || p[9] < 1e-3) return {};
        const double largest = std::fmax(std::fmax(p[7], p[8]), p[9]);
        for (int k = 0; k < 3; ++k) f.shape[s][k] = static_cast<float>(p[k]);
        f.shape[s][3] = static_cast<float>(largest * (1.0 + 2e-5));
        reach = std::fmax(reach, std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) + largest);
    }
    if (reach > 100.0) return {};
    f.reach = static_cast<float>(reach * (1.0 + 2e-5));
    const ::forevervalidator::experimental::TriggerGroups grouped =
            ::forevervalidator::experimental::TriggerGroups::Of(e.distanceTriggers, 3u, f.triggers);
    f.groups = static_cast<std::uint32_t>(grouped.firsts.size() - 1u);
    std::vector<DistanceTrigger> triggers(f.triggers);
    std::vector<DistanceGroup> groups(f.groups);
    std::vector<DistanceTriangle> triangles;
    std::vector<unsigned char> taken(e.distanceTriangleCount);
    for (std::uint32_t at = 0u; at < f.triggers; ++at) {
        const std::uint32_t i = grouped.order[at];
        DistanceTrigger &own = triggers[at];
        const double *t = e.distanceTriggers[i];
        if (e.distanceTriggerMotions[i] != 0u) return {};
        for (int k = 0; k < 9; ++k)
            if (!finite(t[k])) return {};
        if (t[1] < 0.0 || t[2] < 0.0 || t[1] + t[2] > static_cast<double>(e.distanceTriangleCount)) return {};
        own.trigger = i;
        own.slot = t[0] < 0.0 ? -1 : static_cast<std::int32_t>(t[0]);
        own.first = static_cast<std::uint32_t>(triangles.size());
        own.count = static_cast<std::uint32_t>(t[2]);
        double size = 0.0;   // the farthest any coordinate is from the origin
        for (int k = 0; k < 3; ++k) {
            own.origin[k] = 0.5 * (t[3 + k] + t[6 + k]);
            own.lo[k] = static_cast<float>(t[3 + k] - own.origin[k]);
            own.hi[k] = static_cast<float>(t[6 + k] - own.origin[k]);
            size = std::fmax(size, 0.5 * std::fabs(t[6 + k] - t[3 + k]));
        }
        const std::uint32_t first = static_cast<std::uint32_t>(t[1]);
        for (std::uint32_t n = first; n < first + own.count; ++n) {
            if (taken[n] != 0u) return {};
            taken[n] = 1u;
            double a[3][3];
            for (int c = 0; c < 3; ++c) {
                for (int k = 0; k < 3; ++k) {
                    const double v = e.distanceTriangles[n][3 * c + k];
                    if (!finite(v)) return {};
                    a[c][k] = v - own.origin[k];
                    size = std::fmax(size, std::fabs(a[c][k]));
                }
            }
            DistanceTriangle &q = triangles.emplace_back();
            double u[3], v[3], longest = 0.0;
            for (int k = 0; k < 3; ++k) {
                u[k] = a[1][k] - a[0][k];
                v[k] = a[2][k] - a[0][k];
                q.lo[k] = static_cast<float>(std::fmin(std::fmin(a[0][k], a[1][k]), a[2][k]));
                q.hi[k] = static_cast<float>(std::fmax(std::fmax(a[0][k], a[1][k]), a[2][k]));
                longest = std::fmax(longest, std::fmax(std::fabs(u[k]), std::fabs(v[k])));
            }
            const double m[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
            const double length = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
            // (a sliver's side of the plane is not sure in FV's own rounding: no plane for it)
            if (length > 1e-6 * longest * longest * std::fmax(longest, 1.0) && length > 1e-6) {
                double sum = 0.0;
                for (int k = 0; k < 3; ++k) {
                    q.n[k] = static_cast<float>(m[k] / length);
                    sum += m[k] / length * a[0][k];
                }
                q.d = static_cast<float>(sum);
            }
        }
        if (size > 1e4) return {};
        own.room = static_cast<float>(2e-3 + 4e-6 * (size + reach + 10.0));
    }
    for (std::uint32_t g = 0u; g < f.groups; ++g) {
        DistanceGroup &group = groups[g];
        group.first = grouped.firsts[g];
        group.count = grouped.firsts[g + 1u] - group.first;
        double farthest = 0.0;
        for (int k = 0; k < 3; ++k) {
            double lo = 1e300, hi = -1e300;
            for (std::uint32_t at = group.first; at < group.first + group.count; ++at) {
                const double *t = e.distanceTriggers[triggers[at].trigger];
                lo = std::fmin(lo, t[3 + k]);
                hi = std::fmax(hi, t[6 + k]);
            }
            group.lo[k] = static_cast<float>(lo);
            group.hi[k] = static_cast<float>(hi);
            farthest = std::fmax(farthest, std::fmax(std::fabs(lo), std::fabs(hi)));
        }
        group.room = static_cast<float>(2e-3 + 4e-6 * (farthest + reach + 10.0));
    }
    std::vector<unsigned char> packed(sizeof f);
    std::memcpy(packed.data(), &f, sizeof f);
    const auto append = [&](const auto &rows) {
        const auto *const bytes = reinterpret_cast<const unsigned char *>(rows.data());
        packed.insert(packed.end(), bytes, bytes + rows.size() * sizeof(rows[0]));
    };
    append(triggers);
    append(groups);
    append(triangles);
    return packed;
}

// The distance of a point to a box, single precision.
__device__ __forceinline__ float BoxGap(const float x[3], const float lo[3], const float hi[3]) {
    const float dx = fmaxf(fmaxf(lo[0] - x[0], x[0] - hi[0]), 0.0f);
    const float dy = fmaxf(fmaxf(lo[1] - x[1], x[1] - hi[1]), 0.0f);
    const float dz = fmaxf(fmaxf(lo[2] - x[2], x[2] - hi[2]), 0.0f);
    return sqrtf(dx * dx + dy * dy + dz * dz);
}
// Not below b (rounded to single precision).
__device__ __forceinline__ float NotBelow(double b) {
    const float f = static_cast<float>(b);
    return f + fabsf(f) * 1e-6f + 1e-6f;
}

// FV's measurement of triangle t of the trigger against shape s (distance_target::TriggerDistance's loop body, the car's size 1).
__device__ __forceinline__ double PairDistance(const CudaSearchEvaluatorConfiguration &e, std::uint32_t s, std::uint32_t t,
                                               const distance_target::Vec &p, const GmQuat &rotation) {
    using namespace distance_target;
    const double *shape = e.distanceShapes[s];
    const Vec center = Add(p, Rotate(rotation.x, rotation.y, rotation.z, rotation.w,
                                     {ForCarScale(shape[0], 1.0f), ForCarScale(shape[1], 1.0f), ForCarScale(shape[2], 1.0f)}));
    const double ax = rotation.x, ay = rotation.y, az = rotation.z, aw = rotation.w;
    const double bx = shape[3], by = shape[4], bz = shape[5], bw = shape[6];
    const double ox = aw * bx + ax * bw + ay * bz - az * by;
    const double oy = aw * by - ax * bz + ay * bw + az * bx;
    const double oz = aw * bz + ax * by - ay * bx + az * bw;
    const double ow = aw * bw - ax * bx - ay * by - az * bz;
    const double radii[3] = {ForCarScale(shape[7], 1.0f), ForCarScale(shape[8], 1.0f), ForCarScale(shape[9], 1.0f)};
    const Vec inverseRadii{1.0 / radii[0], 1.0 / radii[1], 1.0 / radii[2]};
    const double *at = e.distanceTriangles[t];
    Vec corners[3];
    for (int c = 0; c < 3; ++c) {
        const Vec local = Rotate(-ox, -oy, -oz, ow, Sub({at[3 * c], at[3 * c + 1], at[3 * c + 2]}, center));
        corners[c] = {local.x * inverseRadii.x, local.y * inverseRadii.y, local.z * inverseRadii.z};
    }
    return UnitTriangleDistance(corners, radii);
}

// distance_target::TriggerDistance of f's trigger where that is below `cutoff`, else a number not below it (or 1e300). x: the car's place from
// the trigger's origin.
__device__ __noinline__ double TriggerDistanceWithin(const CudaSearchEvaluatorConfiguration &e, const DistanceFast &f, const DistanceTrigger &trigger,
                                                     const float x[3], const distance_target::Vec &p, const GmQuat &rotation, double cutoff) {
    const float room = trigger.room;
    const std::uint32_t first = static_cast<std::uint32_t>(e.distanceTriggers[trigger.trigger][1]);
    const std::uint32_t count = trigger.count, pairs = count * f.shapes;
    const DistanceTriangle *const triangles = f.Triangles() + trigger.first;
    float centers[CudaSearchMaximumDistanceShapes][3];
    for (std::uint32_t s = 0u; s < f.shapes; ++s) {   // Rotate
        const float *v = f.shape[s];
        const float tx = 2.0f * (rotation.y * v[2] - rotation.z * v[1]), ty = 2.0f * (rotation.z * v[0] - rotation.x * v[2]),
                    tz = 2.0f * (rotation.x * v[1] - rotation.y * v[0]);
        centers[s][0] = x[0] + v[0] + tx * rotation.w + (rotation.y * tz - rotation.z * ty);
        centers[s][1] = x[1] + v[1] + ty * rotation.w + (rotation.z * tx - rotation.x * tz);
        centers[s][2] = x[2] + v[2] + tz * rotation.w + (rotation.x * ty - rotation.y * tx);
    }
    // no less than FV's distance of a pair (infinity: surely behind)
    const auto least = [&](std::uint32_t pair) {
        const std::uint32_t s = pair / count;
        const DistanceTriangle &q = triangles[pair - s * count];
        const float *c = centers[s];
        const float plane = q.n[0] * c[0] + q.n[1] * c[1] + q.n[2] * c[2] - q.d;
        const float gap = fmaxf(fabsf(plane), BoxGap(c, q.lo, q.hi));
        return plane < -room ? 3e38f : gap * (1.0f - 1e-5f) - f.shape[s][3] - room;
    };
    std::uint32_t nearest = 0u;
    float low = 3e38f;
    for (std::uint32_t k = 0u; k < pairs; ++k) {
        const float l = least(k);
        if (l < low) low = l, nearest = k;
    }
    float bound = NotBelow(cutoff);
    double best = 1e300;
    if (low == 3e38f || low >= bound) return best;
    best = PairDistance(e, nearest / count, first + nearest % count, p, rotation);
    bound = fminf(bound, NotBelow(best));
    // (the lanes look on for their next pair, then measure it together)
    for (std::uint32_t k = 0u;; ++k) {
        for (; k < pairs; ++k) {
            const float l = least(k);
            if (k != nearest && l != 3e38f && l < bound) break;
        }
        if (k >= pairs) return best;
        best = fmin(best, PairDistance(e, k / count, first + k % count, p, rotation));
        bound = fminf(bound, NotBelow(best));
    }
}

// distance_target::CarDistance where that is below `cutoff`, else a number not below it (or 1e300), for the race's own car at its
// size (BuildDistanceFast's evaluator).
__device__ inline double CarDistanceWithin(const CudaSearchEvaluatorConfiguration &e, const DistanceFast &f, const CudaCheckpointSlots &passed,
                                           const GmVec3 &position, const GmQuat &rotation, double cutoff) {
    const distance_target::Vec p{position.x, position.y, position.z};
    const DistanceTrigger *const triggers = f.Triggers();
    const DistanceGroup *const groups = f.Groups();
    bool open = false;
    for (std::uint32_t i = 0u; f.anySlot != 0u && i < f.triggers; ++i)
        open = open || triggers[i].slot < 0 || !distance_target::SlotPassed(passed, static_cast<std::uint32_t>(triggers[i].slot));
    double best = 1e300;
    float bound = NotBelow(cutoff);
    const float place[3] = {position.x, position.y, position.z};
    std::uint32_t group = 0u;   // (one loop for groups and triggers: the lanes measure together)
    for (std::uint32_t i = 0u; i < f.triggers; ++i) {
        for (; group < f.groups && groups[group].first == i; ++group) {
            const DistanceGroup &around = groups[group];
            if (f.groups == 1u || BoxGap(place, around.lo, around.hi) * (1.0f - 1e-5f) - f.reach - around.room < bound) {
                ++group;
                break;
            }
            i += around.count;
        }
        if (i == f.triggers) break;
        const DistanceTrigger &trigger = triggers[i];
        if (open && trigger.slot >= 0 && distance_target::SlotPassed(passed, static_cast<std::uint32_t>(trigger.slot))) continue;
        const float x[3] = {static_cast<float>(p.x - trigger.origin[0]), static_cast<float>(p.y - trigger.origin[1]),
                            static_cast<float>(p.z - trigger.origin[2])};
        if (BoxGap(x, trigger.lo, trigger.hi) * (1.0f - 1e-5f) - f.reach - trigger.room >= bound) continue;
        const double *t = e.distanceTriggers[trigger.trigger];
        // TriggerPlace::BoxDistance
        const double dx = fmax(fmax(t[3] - p.x, 0.0), p.x - t[6]);
        const double dy = fmax(fmax(t[4] - p.y, 0.0), p.y - t[7]);
        const double dz = fmax(fmax(t[5] - p.z, 0.0), p.z - t[8]);
        const double coarse = sqrt(dx * dx + dy * dy + dz * dz) - e.values[6] * FarthestScale({1.0f, 1.0f, 1.0f});
        best = fmin(best, coarse > 4.0 ? coarse : TriggerDistanceWithin(e, f, trigger, x, p, rotation, fmin(best, cutoff)));
        bound = fminf(bound, NotBelow(best));
    }
    return best;
}

#endif
