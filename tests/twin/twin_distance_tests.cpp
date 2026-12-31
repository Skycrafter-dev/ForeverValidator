// The cards' Distance measurement (src/twin/gpu/tw_gpu_distance.cuh) against FV's evaluator code, both on the processor: random
// triggers, triangles, shapes and cars, near and far, with cutoffs around the answer. Below the cutoff the numbers are the same
// bits; else both say that nothing is below it. And whole judges (OnTickTargets) on random runs: the same best as FV's order of
// evaluation gives, except where a candidate cannot beat the incumbent.
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __constant__ static
using std::isfinite;
using std::isnan;
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
#define TW_JUDGE_ON_PROCESSOR 1
#include "gpu/tw_gpu_judge.cuh"

namespace tw::gpu::dev {
GmIso4 MovedBlockLocation(const tmunlimiter_motion::Keys &, const GmIso4 &placed, std::uint32_t) { return placed; }
}

namespace fj = tw::gpu::fvjudge;

static std::mt19937 rng(20261229u);
static double In(double lo, double hi) { return lo + (hi - lo) * (static_cast<double>(rng()) / 4294967295.0); }
static bool One(unsigned n) { return rng() % n == 0u; }

static int failures = 0;

static void Shapes(fj::CudaSearchEvaluatorConfiguration &e) {
    e.distanceShapeCount = 1u + rng() % 8u;
    double reach = 0.0;
    for (std::uint32_t s = 0u; s < e.distanceShapeCount; ++s) {
        double *p = e.distanceShapes[s];
        for (int k = 0; k < 3; ++k) p[k] = In(-1.5, 1.5);
        double q[4], n = 0.0;
        for (double &v : q) v = In(-1.0, 1.0), n += v * v;
        for (int k = 0; k < 4; ++k) p[3 + k] = One(3) ? (k == 3 ? 1.0 : 0.0) : q[k] / std::sqrt(n);
        n = 0.0;
        for (int k = 3; k < 7; ++k) n += p[k] * p[k];
        for (int k = 3; k < 7; ++k) p[k] /= std::sqrt(n);
        for (int k = 7; k < 10; ++k) p[k] = In(0.2, 1.8);
        reach = std::fmax(reach, std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) + std::fmax(p[7], std::fmax(p[8], p[9])));
    }
    e.values[6] = reach * (One(4) ? 0.7 : 1.0);   // (FV's own radius is used as it is)
}

// The evaluator's tables; of the last one that Triggers made.
static std::vector<std::array<double, 9>> triggerRows, triangleRows;
static std::vector<std::uint32_t> motionRows;

static void Triggers(fj::CudaSearchEvaluatorConfiguration &e) {
    e.distanceTriggerCount = One(2) ? 1u : One(4) ? 1u + rng() % 150u : 1u + rng() % 6u;
    e.distanceTriangleCount = 0u;
    triggerRows.assign(e.distanceTriggerCount, {});
    triangleRows.assign(16u * e.distanceTriggerCount, {});
    motionRows.assign(e.distanceTriggerCount, 0u);
    e.distanceTriggers = reinterpret_cast<const double (*)[9]>(triggerRows.data());
    e.distanceTriangles = reinterpret_cast<const double (*)[9]>(triangleRows.data());
    e.distanceTriggerMotions = motionRows.data();
    for (std::uint32_t i = 0u; i < e.distanceTriggerCount; ++i) {
        double *t = triggerRows[i].data();
        const double at[3] = {In(0.0, 1024.0), In(0.0, 200.0), In(0.0, 1024.0)};
        const std::uint32_t count = 1u + rng() % 16u;
        t[0] = One(4) ? -1.0 : static_cast<double>(rng() % 40u);
        t[1] = e.distanceTriangleCount;
        t[2] = count;
        for (int k = 0; k < 3; ++k) t[3 + k] = 1e300, t[6 + k] = -1e300;
        const double size = One(3) ? 2.0 : 16.0;
        for (std::uint32_t n = 0u; n < count; ++n) {
            double *c = triangleRows[e.distanceTriangleCount++].data();
            const bool flat = One(2);   // on a plane across an axis, as gates are
            const int axis = static_cast<int>(rng() % 3u);
            const double off = In(-size, size);
            const bool sliver = One(12);
            for (int k = 0; k < 9; ++k) c[k] = at[k % 3] + (flat && k % 3 == axis ? off : In(-size, size));
            if (sliver)
                for (int k = 0; k < 3; ++k) c[6 + k] = c[k] + (c[3 + k] - c[k]) * 0.5 + In(-1e-5, 1e-5);
            for (int k = 0; k < 9; ++k) {
                t[3 + k % 3] = std::fmin(t[3 + k % 3], c[k]);
                t[6 + k % 3] = std::fmax(t[6 + k % 3], c[k]);
            }
        }
    }
}

struct Car {
    fj::GmVec3 p;
    fj::GmQuat q;
    fj::CudaCheckpointSlots slots;
};
static Car Place(const fj::CudaSearchEvaluatorConfiguration &e) {
    const double *t = e.distanceTriggers[rng() % e.distanceTriggerCount];
    const double far = One(4) ? 60.0 : One(3) ? 0.5 : 4.0;
    Car c;
    float *p = &c.p.x;
    for (int k = 0; k < 3; ++k) p[k] = static_cast<float>(In(t[3 + k] - far, t[6 + k] + far));
    double q[4], n = 0.0;
    for (double &v : q) v = In(-1.0, 1.0), n += v * v;
    c.q = {static_cast<float>(q[0] / std::sqrt(n)), static_cast<float>(q[1] / std::sqrt(n)), static_cast<float>(q[2] / std::sqrt(n)),
           static_cast<float>(q[3] / std::sqrt(n))};
    c.slots.words[0] = One(2) ? 0u : rng();
    c.slots.words[1] = One(2) ? 0u : rng();
    return c;
}

static void Distances() {
    auto e = std::make_unique<fj::CudaSearchEvaluatorConfiguration>();
    std::vector<unsigned char> made;
    const fj::GmVec3 one{1.0f, 1.0f, 1.0f};
    unsigned near = 0u, below = 0u, total = 0u;
    for (int n = 0; n < 4000 && failures < 5; ++n) {
        e = std::make_unique<fj::CudaSearchEvaluatorConfiguration>();
        e->kind = fj::CudaSearchEvaluatorKind::Distance;
        e->values[3] = One(2) ? -1.0 : 0.0;
        Shapes(*e);
        Triggers(*e);
        made = fj::BuildDistanceFast(*e);
        const auto *const f = reinterpret_cast<const fj::DistanceFast *>(made.data());
        if (made.empty()) {
            std::printf("FAILED: no bounds for evaluator %d\n", n);
            ++failures;
            return;
        }
        for (int k = 0; k < 40; ++k) {
            const Car c = Place(*e);
            const double want = fj::distance_target::CarDistance(*e, c.slots, c.p, c.q, 0u, one, 0u);
            const double cutoffs[5] = {1e301, want + 1e-3, want, want - 1e-3, want + In(-3.0, 3.0)};
            for (const double cutoff : cutoffs) {
                const double got = fj::CarDistanceWithin(*e, *f, c.slots, c.p, c.q, cutoff);
                const bool same = want < cutoff ? std::memcmp(&got, &want, sizeof got) == 0 : got >= cutoff;
                ++total;
                below += want < cutoff ? 1u : 0u;
                near += want < 4.0 ? 1u : 0u;
                if (!same) {
                    std::printf("FAILED: evaluator %d car %d: %.17g, FV %.17g, cutoff %.17g\n", n, k, got, want, cutoff);
                    ++failures;
                }
            }
        }
    }
    std::printf("distances: %u, %u near, %u below their cutoff\n", total, near, below);
}

// Runs judged with and without what the cards leave out: driving at a trigger, sometimes through it.
static void Judges() {
    auto e = std::make_unique<fj::CudaSearchEvaluatorConfiguration>();
    std::vector<unsigned char> made;
    unsigned reached = 0u, dropped = 0u, equal = 0u;
    for (int n = 0; n < 6000 && failures < 5; ++n) {
        e = std::make_unique<fj::CudaSearchEvaluatorConfiguration>();
        const bool distance = !One(3);
        e->kind = distance ? fj::CudaSearchEvaluatorKind::Distance : fj::CudaSearchEvaluatorKind::CheckpointEvent;
        Shapes(*e);
        Triggers(*e);
        e->values[0] = One(3) ? 1.0 : 0.0;
        e->values[1] = static_cast<double>(rng() % 3u);
        e->values[2] = 1.0;
        e->values[3] = -1.0;
        tw::gpu::JudgeConfig c;
        c.kind = static_cast<std::uint32_t>(e->kind);
        c.evaluationStartTimeMs = 100;
        c.evaluationEndTimeMs = 2000;
        c.requiredCheckpoints = 3u;
        c.requiredLaps = 1u;
        c.targets = 1u;
        c.evaluator = e.get();
        made = distance ? fj::BuildDistanceFast(*e) : std::vector<unsigned char>{};
        if (distance && made.empty()) ++failures;
        c.distanceFast = distance && !One(5) ? made.data() : nullptr;
        const unsigned reachAt = One(2) ? ~0u : rng() % 60u;
        const Car start = Place(*e);
        const float v[3] = {static_cast<float>(In(-1.0, 1.0)), static_cast<float>(In(-0.2, 0.2)), static_cast<float>(In(-1.0, 1.0))};
        tw::gpu::JudgeState fv, plain, late;
        std::uint8_t ends[3] = {};
        const double incumbent = One(3) ? 100.0 + 10.0 * (rng() % 60u) : 1e12 + 1e6 * (rng() % 4u) + In(-2.0, 40.0);
        for (int pass = 0; pass < 3; ++pass) {   // FV's order; the cards' without an incumbent; with one
            tw::gpu::JudgeState &j = pass == 0 ? fv : pass == 1 ? plain : late;
            c.incumbentValid = pass == 2 ? 1u : 0u;
            c.incumbentScore = incumbent;
            tw::model::TwinState s{};
            tw::gpu::PreviousTick previous{};
            for (std::uint32_t t = 0u; t < 60u && ends[pass] == tw::gpu::kJudgeContinue; ++t) {
                previous.counters[0] = s.lapCpCount, previous.counters[1] = s.cpEvents, previous.counters[2] = s.laps, previous.counters[3] = s.finishCount;
                for (int k = 0; k < 3; ++k) s.pos[k] = (&start.p.x)[k] + v[k] * static_cast<float>(t);
                for (int k = 0; k < 4; ++k) s.quat[k] = (&start.q.x)[k];
                if (t == reachAt) {
                    if (e->values[0] != 0.0 && One(1)) {
                        s.finishCount += 1u, s.cpEvents += 1u + (3u - s.lapCpCount), s.laps = 1u, s.lapCpCount = 0u, s.raceCompleted = 1u;
                    } else {
                        s.lapCpCount += 1u, s.cpEvents += 1u, s.cpSlots[0] |= 1u << (t % 32u);
                    }
                }
                const std::int64_t time = c.branchTimeMs + static_cast<std::int64_t>(t + 1u) * c.tickDurationMs;
                if (pass != 0) {
                    ends[pass] = fj::OnTickTargets(c, t, s, 0u, previous, 0u, false, 0u, 1u, j, nullptr, nullptr);
                    continue;
                }
                if (time < c.evaluationStartTimeMs) continue;
                fj::CudaCandidatePhysicsState state;
                fj::ReadState(s, previous, 0u, c, state);
                const fj::CheckpointProgressBefore before{previous.counters[0], previous.counters[1], previous.counters[2], previous.counters[3]};
                fj::DeviceSample sample;
                if (fj::CheckpointEventAccepted(*e, state, before, nullptr)) {
                    sample.score = sample.timeMs = static_cast<double>(time);
                    if (!distance || !j.valid || sample.score < j.score) fj::SetBest(j, sample, j.evaluationIndex);
                    ends[pass] = tw::gpu::kJudgeDone;
                } else if (!distance) {
                    ++j.evaluationIndex;
                    if (s.raceCompleted) ends[pass] = tw::gpu::kJudgeDone;
                } else {
                    bool reported = false;
                    sample = fj::EvaluateState(*e, state, state.body.temporary.position, state.body.temporary.linearSpeed,
                                               static_cast<double>(time - 10), static_cast<double>(time), 0u, &reported);
                    if (sample.valid && (!j.valid || sample.score < j.score)) fj::SetBest(j, sample, j.evaluationIndex);
                    ++j.evaluationIndex;
                }
            }
        }
        const auto same = [](const tw::gpu::JudgeState &a, const tw::gpu::JudgeState &b) {
            return a.valid == b.valid && (a.valid == 0u || (a.score == b.score && a.timeMs == b.timeMs && a.detail0 == b.detail0 &&
                                                            a.detail1 == b.detail1 && a.evaluationTick == b.evaluationTick));
        };
        if (!same(fv, plain) || ends[0] != ends[1] || fv.evaluationIndex != plain.evaluationIndex) {
            std::printf("FAILED: run %d: valid %d score %.17g tick %u end %d, FV valid %d %.17g %u %d\n", n, plain.valid, plain.score, plain.evaluationTick,
                        ends[1], fv.valid, fv.score, fv.evaluationTick, ends[0]);
            ++failures;
        }
        // with an incumbent: as good or better, the same; worse, no result or one that is worse
        const bool counts = fv.valid != 0u && fv.score <= incumbent;
        if (counts ? !same(fv, late) : late.valid != 0u && late.score <= incumbent) {
            std::printf("FAILED: run %d with incumbent %.17g: valid %d %.17g, FV %d %.17g\n", n, incumbent, late.valid, late.score, fv.valid, fv.score);
            ++failures;
        }
        reached += fv.valid != 0u && fv.score < 1e12 ? 1u : 0u;
        dropped += !counts ? 1u : 0u;
        equal += counts ? 1u : 0u;
    }
    std::printf("runs: 6000, %u reached the target, %u no better than the incumbent, %u that count\n", reached, dropped, equal);
}

int main() {
    Distances();
    Judges();
    std::printf(failures == 0 ? "ok\n" : "%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
