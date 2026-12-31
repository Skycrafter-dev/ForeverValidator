// The device's candidate generation (src/twin/fv/twin_search_device.cu) on the processor, its real code thread by thread:
// its random numbers, normalization and passes against FV's (the kernels' own checks), and whole candidates of random
// programs (every kind of pass, segments, draw budgets) against CandidateGenerator, which every engine's candidates equal.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define __device__
#define __host__
#define __global__ static
#define __constant__ static
#define __forceinline__ inline
#define __noinline__
#define __launch_bounds__(...)
#define TW_GRID_CONSTANT
struct uint4 { unsigned x, y, z, w; };
struct Index { unsigned x; };
static Index blockIdx{0u}, blockDim{1u}, threadIdx{0u};
static unsigned atomicAdd(unsigned *p, unsigned v) { const unsigned o = *p; *p += v; return o; }
template <class T> T __shfl_up_sync(unsigned, T v, unsigned) { return v; }   // (the scan is not run here)
using std::min;
#define TW_SEARCH_DEVICE_ON_PROCESSOR 1
#include "fv/twin_search_device.cu"

namespace fv = forevervalidator::simulation;
namespace ts = forevervalidator::simulation::twin_search;
using Event = fv::CudaSearchInputEvent;
using Kind = fv::CudaSearchModifierKind;

static int failures = 0;
static void Expect(bool ok, const char *what) {
    if (ok) return;
    ++failures;
    std::printf("FAILED: %s\n", what);
}

static void Checks() {
    constexpr unsigned threads = 512u;
    constexpr unsigned K = ts::kCheckEvents;
    std::vector<std::uint32_t> a(ts::device_extract::DeviceMt19937::kWords * threads), b(624u * threads), lists(2u * K * threads),
            words(2u * 700u * threads);
    std::vector<Event> arrays(7u * K * threads);
    std::vector<double> weights(ts::kCheckWeights);
    for (unsigned i = 0u; i < weights.size(); ++i) weights[i] = static_cast<double>((i * 2654435761u) % 1000u) / 999.0;
    unsigned bad = 0u;
    for (threadIdx.x = 0u; threadIdx.x < threads; ++threadIdx.x) ts::GeneratorCheckKernel(a.data(), b.data(), threads, &bad);
    Expect(bad == 0u, "random numbers");
    bad = 0u;
    for (threadIdx.x = 0u; threadIdx.x < threads; ++threadIdx.x) ts::NormalizeCheckKernel(arrays.data(), threads, &bad);
    Expect(bad == 0u, "normalization");
    bad = 0u;
    for (threadIdx.x = 0u; threadIdx.x < threads; ++threadIdx.x)
        ts::ModifierCheckKernel(arrays.data(), lists.data(), words.data(), weights.data(), threads, &bad);
    std::printf("passes: %u of %u threads differ\n", bad, threads);
    Expect(bad == 0u, "passes");
}

struct Random {
    std::mt19937 g;
    int In(int lo, int hi) { return lo + static_cast<int>(g() % static_cast<unsigned>(hi - lo + 1)); }
    bool One(int n) { return g() % static_cast<unsigned>(n) == 0u; }
};

static ts::MutationProgram Program(Random &r) {
    ts::MutationProgram p;
    p.tickDurationMs = 10u;
    const int window = r.In(20, 200);   // ticks
    int t = 0;
    const int gap = r.In(0, 12);
    while (t < window) {
        const int action = r.One(3) ? r.In(1, 6) : 4;
        p.baselineInputs.push_back(action == 4 ? Event{t * 10, 4u, 2u, r.In(-65536, 65536)}
                                   : action == 2 && r.One(2) ? Event{t * 10, 2u, 2u, r.In(-65536, 65536)}
                                                             : Event{t * 10, static_cast<std::uint32_t>(action), 1u, r.In(0, 1)});
        t += r.In(0, gap);
        if (gap == 0) ++t;
        if (p.baselineInputs.size() > 300u) break;
    }
    // canonical as the sessions' (per time and action the last event)
    std::vector<Event> canonical;
    for (const Event &e : p.baselineInputs) {
        bool replaced = false;
        for (Event &c : canonical)
            if (c.timeMs == e.timeMs && c.action == e.action) c = e, replaced = true;
        if (!replaced) canonical.push_back(e);
    }
    p.baselineInputs = canonical;
    p.baselineInputsCanonical = true;
    if (r.One(8)) std::shuffle(p.baselineInputs.begin(), p.baselineInputs.end(), r.g), p.baselineInputsCanonical = false;
    std::size_t growth = 0u;
    const int passes = r.In(1, 5);
    for (int k = 0; k < passes; ++k) {
        fv::CudaSearchModifierConfiguration m{};
        const Kind kinds[5] = {Kind::RandomSteering, Kind::ExistingEvent, Kind::SmoothSteering, Kind::InputInsertion, Kind::InputDeletion};
        m.kind = kinds[r.In(0, 4)];
        const int from = r.One(2) ? 0 : r.In(0, window - 1);
        m.window.minimumTimeMs = from * 10;
        m.window.maximumTimeMs = r.In(from, window) * 10;
        m.window.seed = r.g();
        m.minimumCount = static_cast<std::uint32_t>(r.In(0, 3));
        m.maximumCount = m.minimumCount + static_cast<std::uint32_t>(r.In(0, 5));
        m.optionFlags = r.g() & 31u;
        m.timeParameterMs = r.In(0, 20) * 10;
        m.analogMinimum = r.In(-65536, 0);
        m.analogMaximum = r.In(0, 65536);
        m.secondaryAnalogMinimum = r.In(-65536, 0);
        m.secondaryAnalogMaximum = r.In(0, 65536);
        m.weightOffset = static_cast<std::uint32_t>(p.smoothWeights.size());
        for (int i = 0; i <= 21; ++i) p.smoothWeights.push_back(r.In(0, 1000) / 1000.0);
        for (fv::CudaSearchChannel *c : {&m.steering, &m.accelerate, &m.brake}) {
            c->enabled = r.One(3) ? 0u : 1u;
            c->minimumCount = static_cast<std::uint32_t>(r.In(0, 2));
            c->maximumCount = c->minimumCount + static_cast<std::uint32_t>(r.In(0, 4));
            c->maximumHoldMs = r.One(2) ? 0 : r.In(1, 30) * 10;
            growth += 2u * c->maximumCount;
        }
        if (m.kind == Kind::SmoothSteering) growth += m.minimumCount * (2u * static_cast<std::size_t>(m.timeParameterMs) / 10u + 2u);
        p.modifiers.push_back(m);
    }
    const bool segments = p.baselineInputsCanonical && r.One(4);
    if (segments) {
        int at = 0;
        while (at < window) {
            const int end = std::min(window, at + r.In(2, 40));
            p.segments.push_back({at * 10, end * 10});
            at = end + 1 + r.In(0, 3);
        }
        p.changedSegmentCount = static_cast<std::uint32_t>(r.In(1, static_cast<int>(std::min<std::size_t>(p.segments.size(), 4u))));
        growth = (growth + 10u) * p.changedSegmentCount;
    }
    p.eventCapacity = static_cast<std::uint32_t>(p.baselineInputs.size() + (r.One(10) ? growth / 3u : growth + 2u));
    p.mutableBoundaryControls.steerValue = r.In(-65536, 65536);
    p.mutableBoundaryControls.accelerate = r.One(2);
    p.mutableBoundaryControls.brake = r.One(3);
    p.mutableFromTimeMs = 10;
    return p;
}

static void Candidates() {
    Random r{std::mt19937(20261229u)};
    unsigned budgets = 0u, exceeded = 0u, changed = 0u;
    for (int n = 0; n < 3000; ++n) {
        const ts::MutationProgram p = Program(r);
        ts::CandidateGenerator host(p);
        ts::GenParams P{};
        P.base = p.baselineInputs.data();
        P.modifiers = p.modifiers.data();
        P.segments = p.segments.data();
        P.smoothWeights = p.smoothWeights.data();
        P.baseCount = static_cast<std::uint32_t>(p.baselineInputs.size());
        P.modifierCount = static_cast<std::uint32_t>(p.modifiers.size());
        P.segmentCount = static_cast<std::uint32_t>(p.segments.size());
        P.changedSegmentCount = p.changedSegmentCount;
        P.tickDurationMs = p.tickDurationMs;
        P.capacity = p.eventCapacity;
        P.boundary = p.mutableBoundaryControls;
        P.canonical = p.baselineInputsCanonical ? 1u : 0u;
        P.budget = ts::DrawBudget(p);
        budgets += P.budget != 0u ? 1u : 0u;
        std::vector<Event> events(p.eventCapacity + 1u), temporary(p.eventCapacity + 1u), pass(p.eventCapacity + 1u);
        std::vector<std::uint32_t> eligible(p.eventCapacity + 1u), words(ts::device_extract::DeviceMt19937::kWords);
        ts::device_extract::DeviceMt19937 random(words.data(), 0u, 1u);
        random.SetBudget(P.budget);
        for (int k = 0; k < 20; ++k) {
            const std::uint64_t id = (static_cast<std::uint64_t>(r.g()) << 32) ^ r.g();
            ts::GeneratedCandidate want;
            host.Generate(id, false, &want);
            std::uint8_t status = 0u;
            std::uint32_t mutations = 0u;
            const std::uint32_t count = ts::GenerateOne(P, id, random, events.data(), temporary.data(), pass.data(), eligible.data(),
                                                        &status, &mutations);
            const bool over = want.status == ts::CandidateStatus::CapacityExceeded;
            bool same = over == (status != 0u);
            if (over) {
                ++exceeded;
            } else if (same) {
                same = mutations == want.mutationCount && count == want.events.size();
                changed += mutations != 0u ? 1u : 0u;
                for (std::uint32_t i = 0u; same && i < count; ++i) {
                    const Event &x = events[i], &y = want.events[i];
                    same = x.timeMs == y.timeMs && x.action == y.action && x.valueKind == y.valueKind && x.value == y.value;
                }
            }
            if (!same) {
                std::printf("program %d candidate %d differs\n", n, k);
                Expect(false, "candidates");
                if (failures > 10) return;
            }
        }
    }
    std::printf("candidates: 60000, %u changed, %u past the capacity; %u of 3000 programs with a draw budget\n", changed, exceeded, budgets);
    Expect(changed > 30000u && exceeded > 100u && budgets > 500u, "the programs cover what they should");
}

// Whole slots (GenerateSlots): their controls against CandidateGenerator's events played by hand, and on a map with scripts what the
// scripts hear in each tick, as the control plan lists it (ReplayScriptInputs::Add), and on a Stunts map the keys' last changes at
// each tick (StuntsFromState).
static void Slots() {
    Random r{std::mt19937(7u)};
    unsigned heard = 0u, slots = 0u, changes = 0u;
    for (int n = 0; n < 600; ++n) {
        const ts::MutationProgram p = Program(r);
        ts::CandidateGenerator host(p);
        constexpr std::uint32_t kSlots = 8u, kTicks = 220u;
        const std::size_t cap = p.eventCapacity + 1u;
        ts::GenParams P{};
        P.base = p.baselineInputs.data();
        P.modifiers = p.modifiers.data();
        P.segments = p.segments.data();
        P.smoothWeights = p.smoothWeights.data();
        P.baseCount = static_cast<std::uint32_t>(p.baselineInputs.size());
        P.modifierCount = static_cast<std::uint32_t>(p.modifiers.size());
        P.segmentCount = static_cast<std::uint32_t>(p.segments.size());
        P.changedSegmentCount = p.changedSegmentCount;
        P.tickDurationMs = p.tickDurationMs;
        P.capacity = p.eventCapacity;
        P.boundary = p.mutableBoundaryControls;
        P.canonical = p.baselineInputsCanonical ? 1u : 0u;
        P.mutableFromTimeMs = p.mutableFromTimeMs;
        P.budget = ts::DrawBudget(p);
        P.ticks = kTicks;
        P.n = kSlots;
        P.gen = 1u;
        P.firstId = static_cast<std::uint64_t>(r.g()) << 8;
        P.prefixStop = UINT32_MAX;
        const std::vector<std::uint32_t> bits(kTicks, 1u << 25);
        P.actionBits = bits.data();
        std::vector<Event> events(cap), temporary(cap), pass(cap);
        std::vector<std::uint32_t> eligible(cap), words(ts::device_extract::DeviceMt19937::kWords), controls(kTicks * kSlots), first(kSlots),
                counters(4u), at(kTicks * kSlots);
        std::vector<tw::gpu::ScriptInput> inputs(p.eventCapacity * kSlots + 1u);
        std::vector<ts::DeviceSlot> out(kSlots);
        P.mt = words.data();
        P.controls = controls.data();
        P.first = first.data();
        P.slots = out.data();
        P.counters = counters.data();
        P.heardAt = at.data();
        P.heard = inputs.data();
        std::vector<tw::gpu::StuntChange> stunts(cap * kSlots);
        P.stuntChanges = stunts.data();
        P.stuntPrestartMs = n % 2 == 0 ? 2600u : 0u;
        ts::GenerateSlots(P, 0u, events.data(), temporary.data(), pass.data(), eligible.data());
        for (std::uint32_t s = 0u; s < kSlots; ++s) {
            ts::GeneratedCandidate want;
            host.Generate(P.firstId + s, false, &want);
            const bool over = want.status == ts::CandidateStatus::CapacityExceeded;
            bool same = over == (out[s].status == 2u);
            if (!same || over || !want.active) {
                Expect(same && (over || (out[s].flags & ts::kSlotActive) == 0u), "a slot's status");
                continue;
            }
            ++slots;
            fv::cuda_search_detail::DeviceControlState state = p.mutableBoundaryControls;
            std::size_t next = 0u;
            const auto started = fv::cuda_search_detail::StuntsFromState(state, P.stuntPrestartMs);
            std::uint32_t lastMs[6];
            for (int i = 0; i < 6; ++i) lastMs[i] = started.lastChangeTimeMs[i];
            const tw::gpu::StuntChange *change = stunts.data() + s * cap;
            for (std::uint32_t t = 0u; same && t < kTicks; ++t) {
                for (; (change->at >> 3) <= t; ++change, ++changes) lastMs[change->at & 7u] = change->timeMs;   // (StuntInputsOf)
                ReplayScriptInputs list;
                while (next < want.events.size() && want.events[next].timeMs <= static_cast<std::int64_t>(t + 1u) * 10 - p.mutableFromTimeMs) {
                    const Event &e = want.events[next++];
                    fv::cuda_search_detail::ApplyControlEvent(state, e, p.mutableFromTimeMs);
                    const std::int32_t active = e.valueKind == 1u && e.value != 0 ? 1 : 0;
                    using K = ReplayScriptInputKind;
                    if (e.action == 1u) list.Add({K::Accelerate, active});
                    else if (e.action == 2u) list.Add({K::Gas, e.value});
                    else if (e.action == 3u) list.Add({K::Brake, active});
                    else if (e.action == 4u) list.Add({K::Steer, e.value});
                    else if (e.action == 5u) list.Add({K::SteerLeft, active});
                    else if (e.action == 6u) list.Add({K::SteerRight, active});
                    else if (e.action == 9u) list.Add({K::Respawn, active});
                }
                const auto c = fv::cuda_search_detail::ControlsFromState(state);
                const std::uint32_t word = controls[s * kTicks + t], where = at[s * kTicks + t];
                same = static_cast<std::uint32_t>(static_cast<std::int32_t>(c.steering * 65536.0f)) % (1u << 18) == word % (1u << 18) &&
                       (c.lowSpeedGateA > 0.0f) == ((word >> 18 & 1u) != 0u) && (c.lowSpeedGateB > 0.0f) == ((word >> 19 & 1u) != 0u) &&
                       (word & bits[t]) != 0u && (where & 15u) == list.count;
                const auto keys = fv::cuda_search_detail::StuntsFromState(state, P.stuntPrestartMs);
                for (int i = 0; same && i < 6; ++i) same = keys.lastChangeTimeMs[i] == lastMs[i];
                heard += list.count;
                for (std::uint32_t i = 0u; same && i < list.count; ++i) {
                    const tw::gpu::ScriptInput &x = inputs[(where >> 4) + i];
                    same = x.kind == static_cast<std::uint32_t>(list.inputs[i].kind) && x.value == list.inputs[i].value;
                }
            }
            Expect(same, "a slot's controls, its scripts' inputs or its keys' times");
            if (failures > 10) return;
        }
    }
    std::printf("slots: %u, %u inputs heard by scripts, %u changes of a key\n", slots, heard, changes);
    Expect(slots > 2000u && heard > 10000u && changes > 10000u, "the slots cover what they should");
}

int main() {
    Checks();
    Candidates();
    Slots();
    std::printf(failures == 0 ? "ok\n" : "%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
