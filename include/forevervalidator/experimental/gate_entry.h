#ifndef FOREVERVALIDATOR_EXPERIMENTAL_GATE_ENTRY_H
#define FOREVERVALIDATOR_EXPERIMENTAL_GATE_ENTRY_H

#include <cmath>
#include <cstdint>

#include <forevervalidator/experimental/search_angle.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_GATE_ENTRY_HD __host__ __device__
#else
#define FV_GATE_ENTRY_HD
#endif

// The Gates target, tick by tick: an ordered list of vertical planes across
// the track, every one but the last a waypoint to be passed within its limits,
// the last one scored by the time of its crossing. What an attempt carries from
// one tick to the next is State alone, a plain value: assigning it branches an
// attempt off a shared prefix.
namespace forevervalidator::experimental::gate_entry {

inline constexpr std::uint32_t kMaximumGates = 32u;
inline constexpr double kDegrees = 57.29577951308232;   // in a radian
// Any crossing scores below it, anything else above.
inline constexpr double kMissScoreBase = 1.0e7;

struct Gate {
    double x = 0.0, y = 0.0, z = 0.0;
    double directionX = 0.0, directionZ = 1.0;   // of travel (length 1)
    double lateralMin = -8.0, lateralMax = 8.0;  // + = left of travel
    double heightMin = -4.0, heightMax = 8.0;    // relative to y
    double speedMinKmh = 0.0, speedMaxKmh = 1.0e9;
    double yawMinDeg = 0.0;                      // counter-clockwise from here
    double yawWidthDeg = -1.0;                   // this far; below 0: any heading
    double minimumWheels = 0.0;
};
inline constexpr std::uint32_t kGateDoubles = sizeof(Gate) / sizeof(double);
static_assert(sizeof(Gate) == 14u * sizeof(double), "a gate is numbers only");

struct Settings {
    const Gate *gates = nullptr;
    std::uint32_t count = 0u;
    bool soft = true;         // a miss has a score too
    double yawWeight = 0.5;   // penalty metres per degree outside the window
    double speedWeight = 0.5; // per km/h
};

struct Car {
    double timeMs = 0.0;
    double x = 0.0, y = 0.0, z = 0.0;
    float velocity[3] = {};
    float rotation[4] = {};      // x y z w
    std::uint32_t wheels = 0u;   // on the ground
};

// (all zero at an attempt's beginning)
struct State {
    double bestApproach = 0.0;   // to the next gate so far, metres
    std::uint32_t passed = 0u;
    std::uint16_t approached = 0u;   // there is one
    std::uint16_t complete = 0u;
};

FV_GATE_ENTRY_HD inline double Wrap360(double degrees) {
    const double wrapped = fmod(degrees, 360.0);
    return wrapped < 0.0 ? wrapped + 360.0 : wrapped;
}
FV_GATE_ENTRY_HD inline double Wrap180(double degrees) { return Wrap360(degrees + 180.0) - 180.0; }
FV_GATE_ENTRY_HD inline double Excess(double value, double minimum, double maximum) {
    const double below = minimum - value, above = value - maximum;
    const double most = below > above ? below : above;
    return most > 0.0 ? most : 0.0;
}
FV_GATE_ENTRY_HD inline double YawOf(const float *rotation) {
    const double x = rotation[0], y = rotation[1], z = rotation[2], w = rotation[3];
    return SearchAtan2(2.0 * (x * z + w * y), 1.0 - 2.0 * (x * x + y * y)) * kDegrees;
}
FV_GATE_ENTRY_HD inline double SpeedKmhOf(const float *velocity) {
    const double x = velocity[0], y = velocity[1], z = velocity[2];
    return sqrt((x * x + y * y) + z * z) * 3.6;
}
FV_GATE_ENTRY_HD inline double MissScore(const Settings &settings, std::uint32_t passed, double penalty) {
    return kMissScoreBase + 1.0e6 * static_cast<double>(settings.count - passed) +
            100.0 * (penalty < 9999.0 ? penalty : 9999.0);
}

struct Frame {
    double along, lateral, height;
};
FV_GATE_ENTRY_HD inline Frame FrameOf(const Gate &gate, const Car &car) {
    const double ox = car.x - gate.x, oz = car.z - gate.z;
    return {ox * gate.directionX + oz * gate.directionZ, ox * gate.directionZ - oz * gate.directionX, car.y - gate.y};
}

// One tick the conditions accept (previous: the tick before it, accepted or
// not). Whether it gives a score, lower is better; state.complete says that no
// later tick will.
FV_GATE_ENTRY_HD inline bool Observe(const Settings &settings, const Car &previous, const Car &current,
                                     bool raceCompleted, State &state, double &score, double &timeMs) {
    if (state.complete != 0u) return false;
    const Gate &gate = settings.gates[state.passed];
    const Frame a = FrameOf(gate, previous), b = FrameOf(gate, current);
    if (a.along < 0.0 && b.along >= 0.0) {
        const double fraction = -a.along / (b.along - a.along);
        const double lateral = a.lateral + fraction * (b.lateral - a.lateral);
        const double height = a.height + fraction * (b.height - a.height);
        // (farther out the plane was crossed somewhere else on the map)
        if (!(lateral < gate.lateralMin - 10.0 || lateral > gate.lateralMax + 10.0 || height < gate.heightMin - 8.0 ||
              height > gate.heightMax + 8.0)) {
            const double at = previous.timeMs + fraction * (current.timeMs - previous.timeMs);
            const double speedBefore = SpeedKmhOf(previous.velocity);
            const double speed = speedBefore + fraction * (SpeedKmhOf(current.velocity) - speedBefore);
            double yawExcess = 0.0;
            if (gate.yawWidthDeg >= 0.0) {
                const double yawBefore = YawOf(previous.rotation);
                const double yaw = Wrap180(yawBefore + fraction * Wrap180(YawOf(current.rotation) - yawBefore));
                const double offset = Wrap360(yaw - gate.yawMinDeg);
                if (offset > gate.yawWidthDeg) {
                    const double over = offset - gate.yawWidthDeg, under = 360.0 - offset;
                    yawExcess = over < under ? over : under;
                }
            }
            const double wheels = gate.minimumWheels - static_cast<double>(current.wheels);
            const double penalty = Excess(lateral, gate.lateralMin, gate.lateralMax) +
                    Excess(height, gate.heightMin, gate.heightMax) +
                    settings.speedWeight * Excess(speed, gate.speedMinKmh, gate.speedMaxKmh) +
                    settings.yawWeight * yawExcess + 2.0 * (wheels > 0.0 ? wheels : 0.0);
            if (!(penalty <= 0.0)) {
                state.complete = 1u;
                if (!settings.soft) return false;
                score = MissScore(settings, state.passed, penalty < 4999.0 ? penalty : 4999.0);
                timeMs = at;
                return true;
            }
            if (state.passed + 1u == settings.count) {
                state.complete = 1u;
                score = timeMs = at;
                return true;
            }
            ++state.passed;
            state.approached = 0u;
        }
    }
    if (raceCompleted) state.complete = 1u;
    if (!settings.soft) return false;
    const Gate &next = settings.gates[state.passed];
    const Frame here = FrameOf(next, current);
    const double lateral = Excess(here.lateral, next.lateralMin, next.lateralMax);
    const double height = Excess(here.height, next.heightMin, next.heightMax);
    const double distance = sqrt((here.along * here.along + lateral * lateral) + height * height);
    if (!(distance < (state.approached != 0u ? state.bestApproach - 1e-4 : 1.0e300))) return false;
    state.bestApproach = distance;
    state.approached = 1u;
    score = MissScore(settings, state.passed, 5000.0 + distance);
    timeMs = current.timeMs;
    return true;
}

}  // namespace forevervalidator::experimental::gate_entry

#undef FV_GATE_ENTRY_HD

#endif
