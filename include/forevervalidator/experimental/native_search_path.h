// Shared state machine for Path follow over every native candidate tick.
// One immutable prepared reference and no work allocations inside a judge.
#ifndef FOREVERVALIDATOR_EXPERIMENTAL_NATIVE_SEARCH_PATH_H
#define FOREVERVALIDATOR_EXPERIMENTAL_NATIVE_SEARCH_PATH_H
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_NATIVE_PATH_HD __host__ __device__
#else
#define FV_NATIVE_PATH_HD
#endif

namespace forevervalidator::experimental::search_path {

inline constexpr std::uint32_t kMaxPoints = 12001u;
inline constexpr std::uint32_t kMaxLeadLagTicks = 300u;
FV_NATIVE_PATH_HD inline constexpr std::uint32_t ProjectionCapacity(
        std::uint32_t band) {
    return band != 0u && band <= kMaxLeadLagTicks ? 2u * band + 4u : 0u;
}

constexpr double kSlop = 0.05;
constexpr double kTiny = 1e-8;
constexpr std::uint32_t kNoArrival = UINT32_MAX;
constexpr double kUnreachable = std::numeric_limits<double>::infinity();

struct Position {
    double x, y, z;
};

FV_NATIVE_PATH_HD inline Position Sub(Position a, Position b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
FV_NATIVE_PATH_HD inline double Dot(Position a, Position b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
FV_NATIVE_PATH_HD inline double LengthSquared(Position a) { return Dot(a,a); }
FV_NATIVE_PATH_HD inline bool Finite(double a) { return a >= -DBL_MAX && a <= DBL_MAX; }
FV_NATIVE_PATH_HD inline bool PositionIsValid(Position a) {
    return a.x > -1e6 && a.x < 1e6 && a.y > -1e6 && a.y < 1e6 && a.z > -1e6 && a.z < 1e6;
}
template<class T> FV_NATIVE_PATH_HD inline T Min(T a, T b) { return b < a ? b : a; }
template<class T> FV_NATIVE_PATH_HD inline T Max(T a, T b) { return a < b ? b : a; }
FV_NATIVE_PATH_HD inline double UnitClamp(double t) { return t < 0.0 ? 0.0 : 1.0 < t ? 1.0 : t; }

struct Reference {
    const Position *points;
    const double *arcs;
    Position exit;
    std::uint32_t count;
};

struct Projection {
    double arc, worstSquared;
};

// Caller owns the buffers, all with at least 2 * lead/lag band + 4 entries.
struct Workspace {
    Projection *frontier[2];
    std::uint16_t *queue;
    std::uint32_t capacity;
};

struct Match {
    double progressM = 0.0;
    double worstErrorM = 0.0;
    std::uint32_t arrivalTick = kNoArrival;
};

struct State {
    Match match;
    Position previous{};
    double traveled = 0.0;
    std::uint32_t tick = 0u;
    std::uint32_t size = 0u;
    bool reverse = false;
    bool stopped = false;
};

FV_NATIVE_PATH_HD inline std::uint32_t FirstArcNotBelow(const double *arcs, std::uint32_t count, double value) {
    std::uint32_t lo = 0u;
    while (count != 0u) {
        const auto half = count / 2u;
        const auto middle = lo + half;
        if (arcs[middle] < value) {
            lo = middle + 1u;
            count -= half + 1u;
        } else {
            count = half;
        }
    }
    return lo;
}

FV_NATIVE_PATH_HD inline Match Observe(const Reference &reference, Workspace workspace, State &state,
                                  Position position, double corridorM, std::uint32_t bandWidth) {
    if (state.stopped) return state.match;
    const auto needed = ProjectionCapacity(bandWidth);
    if (!PositionIsValid(position) || reference.count < 2u ||
        reference.count > kMaxPoints || needed == 0u ||
        reference.points == nullptr || reference.arcs == nullptr ||
        workspace.frontier[0] == nullptr || workspace.frontier[1] == nullptr ||
        workspace.queue == nullptr || workspace.capacity < needed || state.size > needed ||
        (state.tick != 0u && state.size == 0u)) {
        state.stopped = true;
        return state.match;
    }
    const auto *p = reference.points;
    const auto *s = reference.arcs;
    const std::uint32_t last = reference.count - 1u;
    const auto index = state.tick++;
    const auto corridorSquared = corridorM*corridorM;
    auto *prior = workspace.frontier[state.reverse ? 1 : 0];
    auto *next = workspace.frontier[state.reverse ? 0 : 1];
    if (index == 0u) {
        const double errorSquared = LengthSquared(Sub(position, p[0]));
        prior[0] = {0.0, errorSquared};
        state.size = 1u;
        state.previous = position;
        state.match.worstErrorM = sqrt(errorSquared);
        return state.match;
    }
    const std::uint32_t firstSegment = index > bandWidth ? index - bandWidth : 0u;
    const std::uint32_t endSegment = Min(last, index + bandWidth);
    if (index > last + bandWidth) {
        state.stopped = true;
        return state.match;
    }
    const auto previous = state.previous;
    const auto traveledStep = Sub(position, previous);
    const double moved = sqrt(LengthSquared(traveledStep));
    state.previous = position;
    state.traveled += moved;
    const double maxStep = moved + kSlop;
    const double maxArc = state.traveled + Max(kSlop, 0.5*corridorM);
    std::uint32_t nextSize = 0u, head = 0u, tail = 0u, add = 0u;
    const double squaredMotion = moved*moved;
    std::uint32_t vertex = FirstArcNotBelow(s, reference.count, prior[0].arc);
    double lastOutsideArc = 0.0;
    double bestWorstSquared = kUnreachable;
    const auto consider = [&](double arc, double lateralSquared, bool exit) {
        while (vertex < reference.count && s[vertex] + kTiny < arc) {
            const auto displacement = Sub(p[vertex], previous);
            const double t = squaredMotion > 0.0 ? UnitClamp(Dot(displacement,traveledStep)/squaredMotion) : 0.0;
            const Position off{displacement.x-t*traveledStep.x,displacement.y-t*traveledStep.y,
                               displacement.z-t*traveledStep.z};
            if (LengthSquared(off) > corridorSquared) lastOutsideArc = s[vertex];
            ++vertex;
        }
        const double earliest = Max(arc-maxStep,lastOutsideArc);
        while (add < state.size && prior[add].arc <= arc+kTiny) {
            if (Finite(prior[add].worstSquared)) {
                while (tail > head && prior[workspace.queue[tail-1u]].worstSquared >= prior[add].worstSquared) --tail;
                workspace.queue[tail++] = static_cast<std::uint16_t>(add);
            }
            ++add;
        }
        while (tail > head && prior[workspace.queue[head]].arc + kTiny < earliest) ++head;
        if (head == tail || arc > maxArc+kTiny) return;
        const double worst = Max(prior[workspace.queue[head]].worstSquared,lateralSquared);
        next[nextSize++] = {arc,worst};
        bestWorstSquared = Min(bestWorstSquared,worst);
        if (worst <= corridorSquared) {
            state.match.progressM = Max(state.match.progressM,arc);
            if (exit) {
                state.match.arrivalTick = index;
                state.match.worstErrorM = sqrt(worst);
            }
        }
    };
    for (std::uint32_t j = firstSegment; j < endSegment; ++j) {
        const auto segment = Sub(p[j+1u],p[j]);
        const auto offset = Sub(position,p[j]);
        const double norm = LengthSquared(segment);
        const double t = norm > 0.0 ? UnitClamp(Dot(segment,offset)/norm) : 0.0;
        const Position residual{offset.x-t*segment.x,offset.y-t*segment.y,offset.z-t*segment.z};
        consider(s[j]+t*(s[j+1u]-s[j]),LengthSquared(residual),false);
    }
    const auto finalOffset = Sub(position,p[last]);
    const double finalSide = Dot(finalOffset,reference.exit);
    if (endSegment == last && finalSide >= -kTiny) {
        const auto initialOffset = Sub(previous,p[last]);
        const double initialSide = Dot(initialOffset,reference.exit);
        if (initialSide < 0.0 && finalSide > 0.0) {
            const double t = -initialSide/(finalSide-initialSide);
            const Position crossing{initialOffset.x+t*traveledStep.x,initialOffset.y+t*traveledStep.y,
                                    initialOffset.z+t*traveledStep.z};
            consider(s[last],LengthSquared(crossing),true);
        } else {
            consider(s[last],LengthSquared(finalOffset),true);
        }
    }
    if (state.match.arrivalTick == kNoArrival)
        state.match.worstErrorM = Finite(bestWorstSquared)
                ? sqrt(bestWorstSquared) : Max(state.match.worstErrorM,corridorM+kSlop);
    state.reverse = !state.reverse;
    state.size = nextSize;
    state.stopped = state.match.arrivalTick != kNoArrival || nextSize == 0u;
    return state.match;
}

// startMs is inclusive and finishByMs already combines the requested horizon
// and reference's trimmed tick length plus the allowed lag. Building the
// prepared reference itself must still validate its original sampled window.
struct Settings {
    std::int64_t startMs = 0;
    std::int64_t finishByMs = 0;
    std::uint32_t tickMs = 0u;
    std::uint32_t band = 0u;
    double corridorM = 0.0;
};

struct Judge {
    State matcher{};
    bool done = false;
};

// What the judges of a GPU batch may take of the card, and the largest batch
// that leaves: a fixed limit, whatever memory is free (0: no such band).
inline constexpr std::uint64_t kWorkingSetByteBudget = 32u * 1024u * 1024u;
inline constexpr std::uint64_t WorkingSetBytesPerCandidate(std::uint32_t band) {
    return sizeof(Judge) + std::uint64_t{ProjectionCapacity(band)} *
            (2u * sizeof(Projection) + sizeof(std::uint16_t));
}
inline constexpr std::uint32_t MaximumBatchCandidates(std::uint32_t band) {
    return ProjectionCapacity(band) == 0u ? 0u
            : static_cast<std::uint32_t>(kWorkingSetByteBudget / WorkingSetBytesPerCandidate(band));
}

struct Sample {
    double score = 0.0;
    double progressM = 0.0;
    double worstErrorM = 0.0;
    std::int64_t timeMs = 0;
    std::int64_t leadMs = 0;
    bool arrived = false;
    bool valid = false;
};

FV_NATIVE_PATH_HD inline Sample Advance(
        const Reference &reference, const Settings &settings, Workspace workspace,
        Judge &judge, std::int64_t timeMs, Position position, bool raceCompleted) {
    if (judge.done || timeMs < settings.startMs) return {};
    if (settings.tickMs == 0u || settings.tickMs > 1000u ||
        settings.startMs < 0 || settings.startMs > INT32_MAX ||
        ProjectionCapacity(settings.band) == 0u || settings.corridorM < 0.01 ||
        settings.corridorM > 25.0 || !Finite(settings.corridorM) ||
        reference.count < 2u || reference.count > kMaxPoints ||
        reference.points == nullptr || reference.arcs == nullptr ||
        workspace.frontier[0] == nullptr || workspace.frontier[1] == nullptr ||
        workspace.queue == nullptr || workspace.capacity < ProjectionCapacity(settings.band) ||
        !Finite(reference.arcs[reference.count - 1u]) ||
        reference.arcs[reference.count - 1u] < 0.01 ||
        settings.finishByMs < settings.startMs) {
        judge.done = true;
        return {};
    }
    const auto expected = settings.startMs +
            static_cast<std::int64_t>(judge.matcher.tick) * settings.tickMs;
    if (timeMs != expected) {
        // A missing native tick must not look like a faster traversal.
        judge.done = true;
        return {};
    }
    const auto match = Observe(reference, workspace, judge.matcher, position,
                               settings.corridorM, settings.band);
    judge.done = judge.matcher.stopped || timeMs >= settings.finishByMs || raceCompleted;
    if (!judge.done || !Finite(match.worstErrorM)) return {};
    Sample out{};
    out.progressM = match.progressM;
    out.worstErrorM = match.worstErrorM;
    out.timeMs = timeMs;
    out.valid = true;
    if (match.arrivalTick != kNoArrival) {
        out.arrived = true;
        out.leadMs = (static_cast<std::int64_t>(reference.count - 1u) -
                match.arrivalTick) * settings.tickMs;
        out.score = 1.0 +
                (static_cast<std::int64_t>(settings.band) * settings.tickMs + out.leadMs) / 1000.0;
    } else {
        out.score = Min(match.progressM / reference.arcs[reference.count - 1u],
                        0x1.fffffffffffffp-1);
    }
    return out;
}

}  // namespace forevervalidator::experimental::search_path

#undef FV_NATIVE_PATH_HD

#endif
