// The Twin GPU engine's lane runner (src/twin/gpu/tw_gpu_lockstep.cuh) on the processor: its real code, each lane a
// coroutine, a warp's collective operations a rendezvous of its 32 lanes, with a toy car. A batch cut into launches of any
// length must run every tick of every job exactly once, in order, and end: with and without parking, with blocks that start
// late, with finishes, and with more launches queued than needed. (The car itself is checked on the GPUs.)
// [part=1/4]: every fourth batch, starting with the first. Without it, all of them.
#include <ucontext.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// ---- what the runner's headers would bring, for a toy car ----
#define TW_STEP_POLICY_H
#define TW_GPU_TICK_CUH
#define TW_GPU_UTIL_CUH
#define TW_GPU_ARCH_CUH
#define TW_GPU_FINISH_H
#define TW_GPU_SCRIPTS_CUH
#define __HIPCC__ 1   // (GlobalTimer: wall_clock64)
#define __device__
#define __forceinline__ inline
#define __noinline__

struct uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }

namespace emu {
constexpr unsigned kWarp = 32u, kBlock = 64u;
struct Index { unsigned x; };
struct Lane {
    ucontext_t context;
    std::vector<char> stack;
    Index block, thread;
    unsigned rendezvous = 0u;
    bool started = false, done = false;
};
struct Warp {
    unsigned values[2][kWarp] = {};
    unsigned arrived[2] = {0u, 0u};
    unsigned generation[2] = {0u, 1u};
};
ucontext_t scheduler;
std::vector<std::unique_ptr<Lane>> lanes;
std::vector<Warp> warps;
Lane *current = nullptr;
unsigned long long now = 1ull, moved = 0ull;   // the clock; rendezvous and steps, to see a launch that hangs
const std::function<void()> *body = nullptr;

void Yield() { swapcontext(&current->context, &scheduler); }
void Entry() {
    (*body)();
    current->done = true;
    ++moved;
    swapcontext(&current->context, &scheduler);
}
unsigned LaneId() { return current->thread.x % kWarp; }
// Every lane of the warp gives a value and sees all of them.
const unsigned *Meet(unsigned value) {
    Warp &w = warps[(current->block.x * kBlock + current->thread.x) / kWarp];
    const unsigned g = current->rendezvous++, slot = g & 1u;
    if (w.generation[slot] != g) {   // all lanes have left the one before the last
        w.generation[slot] = g;
        w.arrived[slot] = 0u;
    }
    w.values[slot][LaneId()] = value;
    ++w.arrived[slot];
    ++moved;
    while (w.arrived[slot] < kWarp) Yield();
    return w.values[slot];
}
// One launch: `blocks` blocks, at most `resident` at a time (the others start as those end). False: it hangs.
bool Launch(unsigned blocks, unsigned resident, const std::function<void()> &run) {
    body = &run;
    warps.assign(blocks * kBlock / kWarp, Warp{});
    lanes.resize(blocks * kBlock);
    for (unsigned i = 0u; i < lanes.size(); ++i) {
        if (!lanes[i]) lanes[i] = std::make_unique<Lane>();
        Lane &l = *lanes[i];
        l.stack.resize(65536u);
        l.block = {i / kBlock};
        l.thread = {i % kBlock};
        l.rendezvous = 0u;
        l.started = l.done = false;
    }
    for (;;) {
        const unsigned long long before = moved;
        unsigned running = 0u;
        for (unsigned b = 0u; b < blocks; ++b) {
            unsigned done = 0u;
            for (unsigned t = 0u; t < kBlock; ++t) done += lanes[b * kBlock + t]->done ? 1u : 0u;
            if (done == kBlock) continue;
            if (++running > resident) break;
            for (unsigned t = 0u; t < kBlock; ++t) {
                Lane &l = *lanes[b * kBlock + t];
                if (l.done) continue;
                if (!l.started) {
                    getcontext(&l.context);
                    l.context.uc_stack.ss_sp = l.stack.data();
                    l.context.uc_stack.ss_size = l.stack.size();
                    l.context.uc_link = nullptr;
                    makecontext(&l.context, Entry, 0);
                    l.started = true;
                }
                current = &l;
                swapcontext(&scheduler, &l.context);
            }
        }
        if (running == 0u) return true;
        if (moved == before) return false;
    }
}
}  // namespace emu

#define blockIdx (emu::current->block)
#define threadIdx (emu::current->thread)
#define blockDim (emu::Index{emu::kBlock})

inline unsigned __ballot_sync(unsigned, bool p) {
    const unsigned *v = emu::Meet(p ? 1u : 0u);
    unsigned mask = 0u;
    for (unsigned k = 0u; k < 32u; ++k) mask |= v[k] << k;
    return mask;
}
inline bool __any_sync(unsigned m, bool p) { return __ballot_sync(m, p) != 0u; }
inline unsigned __shfl_sync(unsigned, unsigned value, int lane) { return emu::Meet(value)[lane & 31]; }
inline unsigned __reduce_max_sync(unsigned, unsigned value) {
    const unsigned *v = emu::Meet(value);
    unsigned most = 0u;
    for (unsigned k = 0u; k < 32u; ++k) most = v[k] > most ? v[k] : most;
    return most;
}
inline void __syncwarp() { emu::Meet(0u); }
inline int __syncthreads_or(int) { std::abort(); }
inline void __threadfence() {}
inline unsigned long long wall_clock64() { return ++emu::now; }
inline long long clock64() { return 0; }
inline int __ffs(unsigned v) { return __builtin_ffs(static_cast<int>(v)); }
inline int __clz(unsigned v) { return v == 0u ? 32 : __builtin_clz(v); }
inline int __popc(unsigned v) { return __builtin_popcount(v); }
template <class T> void __stcg(T *p, T v) { *p = v; }
template <class T> void __stcs(T *p, T v) { *p = v; }
inline void __stcg(unsigned *p, unsigned v) { *p = v; }
template <class T> T __ldcg(const T *p) { return *p; }
template <class T> T atomicAdd(T *p, T v) { const T old = *p; *p += v; return old; }
template <class T> T atomicMax(T *p, T v) { const T old = *p; if (v > old) *p = v; return old; }
template <class T> T atomicCAS(T *p, T expected, T v) { const T old = *p; if (old == expected) *p = v; return old; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }

inline unsigned Mix(unsigned h, unsigned v) {
    h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
    h *= 0x85ebca6bu;
    return h ^ (h >> 13);
}

namespace tw::math { inline float from_u32(unsigned v) { return static_cast<float>(v); } }
namespace tw::model {
struct alignas(16) TwinState {
    unsigned hash, tickMs, raceCompleted, finishLow;
    unsigned more[8];
};
struct CarForceConsts { bool restAbsorb; };
struct RespTick { unsigned contacts; };
struct CarTickIn { float gas, brake, steer; unsigned tickMs; };
struct ToyClips { unsigned seed; };   // (a map's clips: something at each tick's end)
inline void EndClipTick(const ToyClips &c, TwinState &s, unsigned rotation) { s.hash = Mix(Mix(s.hash, c.seed), rotation); }
inline void MissControls(const TwinState &, CarTickIn &) {}
template <bool kOnlySetups>
void RunRaceClips(const ToyClips &c, TwinState &s, unsigned rotation) { EndClipTick(c, s, rotation); }
}  // namespace tw::model
namespace tw::step {
constexpr float kTickDt = 0.01f;
inline unsigned FvSubstepCount(const model::TwinState &s, float) { return s.hash % 5u; }   // 0 counts as 1
}  // namespace tw::step
namespace tw::race {
struct TwRaceEvents { unsigned raceCompleted; };
struct TwRaceMap { unsigned seed; };
struct TwTickInputs { float gas, brake, steer; };
struct TwFinishSubstep { unsigned tickMs; double start; float duration; };
inline void TwRaceEventsClear(TwRaceEvents &e) { e.raceCompleted = 0u; }
inline bool TwCtlRespawnField(unsigned c) { return (c & 1u) != 0u; }
inline TwTickInputs TwCtlPhysicsInputs(unsigned c) { return {static_cast<float>(c & 3u), 0.0f, static_cast<float>(c >> 16)}; }
inline void TwRaceTickBegin(const TwRaceMap &m, model::TwinState &s, unsigned control, bool, unsigned time, bool, TwRaceEvents &) {
    s.hash = Mix(Mix(s.hash, control), m.seed);
    s.tickMs = time;
}
inline unsigned TwBodyRot(const TwRaceMap &m, const model::TwinState &s) { return m.seed ^ s.tickMs; }
inline void TwStoreFinish(model::TwinState &s, std::uint64_t ns) { s.finishLow = static_cast<unsigned>(ns); }
}  // namespace tw::race
namespace tw::gpu {
struct GpuContacts { unsigned n; };
struct NearKept { unsigned n = 0u; };   // (the toy car meets no triangles)
struct FinishBracket {   // three probes
    unsigned n, sum;
    bool Begin(const race::TwFinishSubstep &sub, float *h) { n = 0u; sum = sub.tickMs; *h = sub.duration; return true; }
    bool Next(bool completed, float *h) { sum = Mix(sum, completed ? 1u : 0u); *h *= 0.5f; return ++n < 3u; }
    bool Valid() const { return true; }
    std::uint64_t LowerNs() const { return sum; }
};
struct DevBuffer {
    void *ptr = nullptr;
    std::size_t bytes = 0u;
    ~DevBuffer() { std::free(ptr); }
    bool Alloc(std::size_t n, std::string *) {
        std::free(ptr);
        bytes = n;
        ptr = n != 0u ? std::aligned_alloc(16u, (n + 15u) / 16u * 16u) : nullptr;
        if (n != 0u) std::memset(ptr, 0xCD, n);   // (nothing may count on zeroed memory)
        return true;
    }
};
}  // namespace tw::gpu
namespace tw::gpu::dev {
struct DevPacks { const race::TwRaceMap *race; const model::ToyClips *clips; };
inline const model::CarForceConsts &CarOf(const DevPacks &, const model::TwinState &) {
    static const model::CarForceConsts car{false};
    return car;
}
template <bool kOnlySetups>
inline void BeginClipTick(const DevPacks &P, model::TwinState &s, unsigned control, model::CarTickIn &, race::TwRaceEvents &ev, unsigned *) {
    race::TwRaceTickBegin(*P.race, s, control, false, s.tickMs + 10u, false, ev);
    if (s.raceCompleted == 0u && s.hash % 101u == 0u) s.raceCompleted = ev.raceCompleted = 1u;   // (a finish that comes to the car)
}
inline void FinishAtTickStart(model::TwinState &s) { race::TwStoreFinish(s, s.tickMs * 1000000ull - 1u); }
template <bool kInline, bool kClips = false, bool kOnlySetups = false>
void RunSubstepK(const DevPacks &, const model::CarForceConsts &, model::TwinState &s, const model::CarTickIn &in, float h, model::RespTick &,
                 race::TwRaceEvents &ev, GpuContacts &, unsigned *, unsigned long long *, NearKept * = nullptr) {
    emu::now += 20u;
    ++emu::moved;
    unsigned bits;
    std::memcpy(&bits, &h, sizeof bits);
    s.hash = Mix(s.hash, bits ^ static_cast<unsigned>(in.steer));
    if (s.raceCompleted == 0u && s.hash % 97u == 0u) s.raceCompleted = ev.raceCompleted = 1u;
}
template <bool kInline, bool kClips, bool kOnlySetups>
void RunSubstep(const DevPacks &, model::TwinState &, const model::CarTickIn &, float, model::RespTick &, race::TwRaceEvents &,
                       GpuContacts &, unsigned *, unsigned long long *) { std::abort(); }
}  // namespace tw::gpu::dev

using cudaStream_t = int;
struct cudaFuncAttributes { int numRegs, localSizeBytes, sharedSizeBytes; };
enum { cudaDevAttrMultiProcessorCount };
inline int cudaGetDevice(int *d) { return *d = 0; }
inline int cudaDeviceGetAttribute(int *v, int, int) { *v = 1; return 0; }
template <class K> int cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *v, K, int, std::size_t) { *v = 4; return 0; }
template <class K> int cudaFuncGetAttributes(cudaFuncAttributes *, K) { return 0; }
inline int cudaMemsetAsync(void *p, int v, std::size_t n, cudaStream_t) { std::memset(p, v, n); return 0; }
namespace tw::gpu { inline bool Check(int e, const char *, std::string *) { return e == 0; } }

#include "../../src/twin/gpu/tw_gpu_lockstep.cuh"

namespace {
using namespace tw;
using gpu::dev::JobRef;

struct ToyJob { std::uint32_t ticks, controls; };
struct ToyResult {
    unsigned hash, ticks, substeps, extra, done;
    bool operator==(const ToyResult &o) const { return std::memcmp(this, &o, sizeof o) == 0; }
};
template <bool Clips>
struct ToyJobs {
    static constexpr bool kSlices = true;
    static constexpr bool kClips = Clips;
    static constexpr bool kOnlySetups = false;
    static constexpr bool kScripts = false;
    static constexpr int kSaveQuads = 1;
    std::uint32_t count;
    const ToyJob *jobs;
    const model::TwinState *start;
    const std::uint32_t *controls;
    ToyResult *results;
    unsigned *order;   // ticks run out of their order
    unsigned judge, next;   // the lane's job's
    model::CarForceConsts car{false};

    JobRef Ref(std::uint32_t j) const { return {0u, start, controls + jobs[j].controls, jobs[j].ticks}; }
    JobRef Job(std::uint32_t j) const { return Ref(j); }
    std::uint32_t Ticks(std::uint32_t j) const { return jobs[j].ticks; }
    void Save(std::uint32_t, const gpu::dev::ParkSlot &p) { *p.at(0) = {judge, next, 0u, 0u}; judge = next = 0xDEADu; }
    void Load(std::uint32_t, const gpu::dev::ParkSlot &p) { judge = p.at(0)->x; next = p.at(0)->y; }
    bool Tick(std::uint32_t j, std::uint32_t t, model::TwinState &s, const race::TwRaceEvents &ev, const model::RespTick &) {
        if (t == 0u) { judge = j; next = 0u; }
        if (t != next) ++*order;
        ++next;
        judge = Mix(Mix(judge, s.hash), Mix(s.finishLow, ev.raceCompleted));
        return judge % 211u != 0u;   // some jobs stop early
    }
    void Done(std::uint32_t j, std::uint32_t ticks, const gpu::dev::LaneCounts &c) {
        results[j] = {ticks == 0u ? 0u : judge, ticks, c.substeps, c.extra, results[j].done + 1u};
    }
    const model::CarForceConsts &Car(const gpu::dev::DevPacks &) const { return car; }
};

constexpr int kToySaveQuads = ToyJobs<false>::kSaveQuads;
struct Setup { unsigned jobs, ticks, resident, quantum, maxRounds; bool clips = false; };

bool Run(const Setup &c, unsigned long long sliceTime, unsigned planned, std::vector<ToyResult> *out, unsigned *launches) {
    std::vector<ToyJob> jobs(c.jobs);
    std::vector<std::uint32_t> controls;
    unsigned h = c.jobs * 31u + c.ticks;
    for (ToyJob &j : jobs) {
        h = Mix(h, 7u);
        j = {h % 23u == 0u ? 0u : 1u + h % c.ticks, static_cast<std::uint32_t>(controls.size())};
        for (unsigned k = 0u; k < j.ticks; ++k) controls.push_back(h = Mix(h, k));
    }
    const model::TwinState start{12345u, 0u, 0u, 0u, {}};
    const race::TwRaceMap map{99u};
    const model::ToyClips clips{77u};
    const gpu::dev::DevPacks packs{&map, &clips};
    std::string error;
    gpu::LaneSpace space;
    const auto kernel = [] {};
    if (!space.Prepare(kernel, emu::kBlock, c.jobs, 0u, &error) ||
        !space.PreparePark(c.jobs, kToySaveQuads, c.quantum, c.quantum / 2u, 2u, 2u, c.maxRounds, &error) ||
        !space.PrepareSlices(kToySaveQuads, sliceTime, &error) || !space.ResetPool(0, &error)) return false;
    out->assign(c.jobs, ToyResult{});
    unsigned order = 0u;
    gpu::dev::SliceWords words{};
    *launches = 0u;
    for (unsigned queued = planned;; queued = *launches) {   // as SearchEngine: what is planned, then as many again while work is left
        for (unsigned k = 0u; k < queued; ++k, ++*launches) {
            words.start = words.open = 0ull;
            const std::function<void()> body = [&] {
                const auto run = [&](auto J) {
                    gpu::dev::RunLanes<decltype(J), false>(&packs, J, space.Rows(*launches, &words), space.Next(), 0u, nullptr);
                };
                if (c.clips) run(ToyJobs<true>{c.jobs, jobs.data(), &start, controls.data(), out->data(), &order, 0u, 0u});
                else run(ToyJobs<false>{c.jobs, jobs.data(), &start, controls.data(), out->data(), &order, 0u, 0u});
            };
            if (!emu::Launch(space.blocks, c.resident, body)) return std::fprintf(stderr, "a launch hangs\n"), false;
        }
        if (words.open == 0ull) break;
        if (*launches > 100000u) return std::fprintf(stderr, "the batch does not end\n"), false;
    }
    if (sliceTime != 0ull && words.ran > *launches) return std::fprintf(stderr, "more launches ran than were queued\n"), false;
    // a launch ends once its warps have looked at the clock and ended their ticks: at most 8 + 11 passes of every lane
    if (sliceTime != 0ull && sliceTime < (1ull << 59) && words.longest > sliceTime + 20ull * 24ull * space.lanes)
        return std::fprintf(stderr, "a launch of %llu took %llu\n", sliceTime, words.longest), false;
    if (order != 0u) return std::fprintf(stderr, "%u ticks out of order\n", order), false;
    for (const ToyResult &r : *out)
        if (r.done != 1u) return std::fprintf(stderr, "a job ended %u times\n", r.done), false;
    return true;
}
}  // namespace

int main(int argc, char **argv) {
    unsigned part = 1u, parts = 1u;
    if (argc > 2 || (argc == 2 && (std::sscanf(argv[1], "part=%u/%u", &part, &parts) != 2 || part < 1u || part > parts))) {
        std::fprintf(stderr, "part=1/4 to part=4/4, or nothing for every batch\n");
        return 2;
    }
    const Setup setups[] = {
            {1u, 40u, 4u, 0u, 3u},   {31u, 25u, 4u, 4u, 3u},  {200u, 30u, 4u, 0u, 3u},  {200u, 30u, 4u, 4u, 3u},
            {500u, 60u, 4u, 4u, 9u}, {500u, 60u, 2u, 4u, 9u}, {900u, 12u, 3u, 4u, 2u},  {300u, 90u, 1u, 3u, 9u},
            {200u, 30u, 4u, 4u, 3u, true}, {500u, 60u, 2u, 4u, 9u, true},
    };
    unsigned batch = 0u, runs = 0u, most = 0u;
    const auto mine = [&] { return batch++ % parts == part - 1u; };
    const auto check = [&](const Setup &c, const std::vector<ToyResult> &whole, unsigned long long time, unsigned planned) {
        std::vector<ToyResult> cut;
        unsigned launches = 0u;
        if (!Run(c, time, planned, &cut, &launches) || cut != whole) {
            std::fprintf(stderr, "FAIL: %u jobs of up to %u ticks, %u blocks at a time, parking %u, launches of %llu: %u launches\n",
                         c.jobs, c.ticks, c.resident, c.quantum, time, launches);
            return false;
        }
        ++runs;
        most = launches > most ? launches : most;
        return true;
    };
    std::vector<ToyResult> whole;
    unsigned launches = 0u;
    for (const Setup &c : setups) {
        if (!Run({c.jobs, c.ticks, c.resident, 0u, c.maxRounds, c.clips}, 0ull, 1u, &whole, &launches)) return 1;
        for (const unsigned long long time : {0ull, 1ull, 3000ull, 20000ull, 77777ull, 300000ull, 1ull << 60}) {
            for (const unsigned planned : {1u, 3u}) {
                if (time == 0ull && planned != 1u) continue;
                if (mine() && !check(c, whole, time, planned)) return 1;
            }
        }
    }
    // many small batches: what is left at a launch's end is often one kind of work only (held, parked, not started)
    unsigned h = 1u;
    for (unsigned k = 0u; k < 1500u; ++k) {
        const auto pick = [&h](unsigned n) { return (h = Mix(h, n)) % n; };
        Setup c{1u + pick(260u), 1u + pick(20u), 1u + pick(4u), pick(4u), 1u + pick(9u), k % 2u == 1u};
        const unsigned long long time = 1ull + pick(60000u);
        const unsigned planned = 1u + pick(2u);
        if (!mine()) continue;
        if (!Run({c.jobs, c.ticks, c.resident, 0u, c.maxRounds, c.clips}, 0ull, 1u, &whole, &launches)) return 1;
        if (!check(c, whole, time, planned)) return 1;
    }
    std::printf("PASS %u of %u batches, up to %u launches each\n", runs, batch, most);
    return 0;
}
