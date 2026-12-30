// Twin GPU engine: the lockstep lane runner (as the CPU's batch runner, src/twin/batch/batch_runner.h): persistent
// threads, each owns a lane; a pass = every live lane runs exactly one substep through the one RunSubstep call
// site; between passes a lane at its tick's end finishes the tick (the finish refinement's substeps are passes
// too), hands the state to the jobs' hook, and begins its next tick or takes the next job from the pool (a global
// counter). Each lane computes exactly what RunTick (tw_gpu_tick.cuh) computes, bit for bit; only the schedule
// differs: warp-mates with different substep counts or tick counts no longer wait for each other.
//
// Jobs (a template parameter, the engine's API for a search, docs/twin/gpu.md "Lane runner"):
//   std::uint32_t count;                                                   jobs in the batch
//   __device__ JobRef Job(std::uint32_t j) const;                          world, start state, controls, ticks
//   __device__ bool Tick(std::uint32_t j, std::uint32_t t, model::TwinState &s, const race::TwRaceEvents &ev,
//                        const model::RespTick &contacts);
//       after tick t of job j (TickEnd done): the state, which the hook may read or replace, and the tick's race
//       events; false stops the job
//   __device__ void Done(std::uint32_t j, std::uint32_t ticks, const LaneCounts &c);
//       job j is over after `ticks` ticks (all of them, or the tick whose hook said stop); its counters
//   __device__ const model::CarForceConsts &Car(const DevPacks &P) const;
//       the car's constants for a world's packs (*P.k, or the same bytes in constant memory)
//   static constexpr bool kClips;                                          every world has clips that change the car
//       (DevPacks::clips): a lane's car is CarOf(P, s), Car is not used
//   static constexpr bool kOnlySetups;                                     ... and nothing but its setup and size (tw_gpu_tick.cuh)
//   static constexpr bool kScripts;                                        every world has scripts (tw_gpu_scripts.cuh)
//   __device__ bool Refines() const;                                       (not there: true) whether the precise finish is wanted;
//       without it a finish's tick is not run again, TwinState's finish time stays as it was, all else is the same
// and, for parking (LaneRows::quantum != 0, chunk 0: a group of jobs set aside between ticks so that a waiting group with
// more ticks left runs, docs/twin/gpu.md "round 8, E"):
//   static constexpr int kSaveQuads;                                       the hook's per-lane state, 16-byte words
//   __device__ JobRef Ref(std::uint32_t j) const;                          as Job, without its side effects (a resume)
//   __device__ std::uint32_t Ticks(std::uint32_t j) const;                 job j's ticks (the pool's next, peeked)
//   __device__ void Save(std::uint32_t j, const ParkSlot &p);              the lane's hook state of job j, parked (word q at
//       p.at(q)); the lane's next job starts afresh
//   __device__ void Load(std::uint32_t j, const ParkSlot &p);              ... resumed
// and, for a batch in several launches (LaneRows::sliceTime != 0, chunk 0; all of the parking's but Ticks):
//   static constexpr bool kSlices = true;
//
// Slices: a launch that ran for sliceTime ends at its lanes' next ticks, and the next launch of the same batch (same lanes,
// rows and pool, LaneRows::launch + 1) goes on from there, so that no launch holds the GPU long whatever the jobs' ticks
// (the display's watchdog resets the driver after 2 s). A lane's job stays with its lane: its state is the tick-start row it
// has anyway, its schedule and the hook's words go to the slice rows. Results are the same bits however the batch is cut.
//
// The finish refinement (TickEnd, race::TwRefineFinish) needs the state at the start of the completing substep:
// instead of a copy at every substep start, the lane keeps the tick's start state (before TickBegin, one copy a
// tick, in global rows) and on a finish runs TickBegin and the substeps before the completing one again from it
// (the same inputs, so the same bits), then the bracket's probes, one substep a pass each.
#ifndef TW_GPU_LOCKSTEP_CUH
#define TW_GPU_LOCKSTEP_CUH

#include <algorithm>
#include <cstring>
#include <string>

#include "policy.h"
#include "tw_gpu_finish.h"
#include "tw_gpu_scripts.cuh"
#include "tw_gpu_tick.cuh"
#include "tw_gpu_util.cuh"
#include "tw_gpu_arch.cuh"
#include "tw_gpu_capacity.h"

namespace tw::gpu::dev {

struct JobRef {
    std::uint32_t world;
    const model::TwinState *start;
    const std::uint32_t *controls;   // the job's first tick's control first
    std::uint32_t ticks;
};

// A job's counters: main substeps (the ticks' own), extra substeps (the finish refinement's replay and probes),
// raw contacts lost.
struct LaneCounts {
    std::uint32_t substeps, extra, lost;
    std::uint32_t replayDiffer;   // kVerify: ticks whose replay from the tick-start copy gave other bits
};

// What the launches of a batch tell each other and the host (zeroed before the batch; start and open before every launch).
struct SliceWords {
    unsigned long long start;     // the launch's first lanes' start (GlobalTimer)
    unsigned long long open;      // the launch ended with work left
    unsigned long long longest;   // the batch's longest launch so far
    unsigned long long ran;       // the batch's launches that found work
};

// Global rows the runner keeps per lane (laneCount lanes): the tick-start state (16-byte word w of lane l at
// tickStart[w * laneCount + l], uint4), and on a finish tick the tick's end state and the completing substep's start state.
// Parking (quantum != 0): a parked job's rows (job-major by word: word w of job j at park[w * cap + j]): its tick-start
// state (kQuads words), its schedule (t, counts), the hook's words; the parked groups' rings by ticks left (queue[b * qcap +
// k]: base job, lane mask, (t << 16) | ticks left, seq = slot + 1 once written; their counters after the pool's, lockstep::kBuckets).
struct LaneRows {
    std::uint32_t *tickStart;
    model::TwinState *end, *finishStart;
    std::uint32_t laneCount;
    uint4 *park;
    uint4 *queue;
    std::uint32_t cap, qcap, quantum, margin;   // a group with `left` ticks left parks for waiting work with more than
    std::uint32_t marginShift;                  // max(margin, left >> marginShift) more
    std::uint32_t poolWindow;                   // ... and for the pool's jobs once it holds at most this many
    std::uint32_t parkJobs;                     // parking in a launch of at most this many jobs
    // slices (sliceTime 0: the launch runs until the jobs are done): per lane kSliceQuads words (its job or kNoJob, t, the
    // warp's tq, lost; substeps, extra) and the hook's (word w of lane l at slice[w * laneCount + l])
    uint4 *slice;
    SliceWords *words;
    unsigned long long sliceTime;   // GlobalTimer's units
    std::uint32_t launch;           // 0: the batch's first
    std::uint32_t slicePasses;      // a warp looks at the clock every so many passes
};

// The device's constant-rate clock: ns on NVIDIA, hipDeviceAttributeWallClockRate on AMD.
__device__ __forceinline__ unsigned long long GlobalTimer() {
#if defined(__HIPCC__)
    return static_cast<unsigned long long>(wall_clock64());
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

// A parked job's hook words (Jobs::Save / Load): word q at p[q * stride].
struct ParkSlot {
    uint4 *p;
    std::uint32_t stride;
    __device__ __forceinline__ uint4 *at(int q) const { return p + static_cast<std::size_t>(q) * stride; }
};

namespace lockstep {

// The pass's substep with forces + integration and the response inlined (tw_gpu_tick.cuh RunSubstep<true>); 0: the
// stages' modules, as v1.
#ifndef TW_GPU_INLINE_STAGES
#define TW_GPU_INLINE_STAGES 1
#endif
constexpr bool kInlineStages = TW_GPU_INLINE_STAGES != 0;

constexpr int kWords = static_cast<int>(sizeof(model::TwinState) / 4);

// Jobs::Refines (TW_GPU_SKIP_REFINE=0: always)
#ifndef TW_GPU_SKIP_REFINE
#define TW_GPU_SKIP_REFINE 1
#endif
template <class Jobs> __device__ __forceinline__ auto RefinesFinish(const Jobs &jobs, int) -> decltype(jobs.Refines()) {
    return TW_GPU_SKIP_REFINE == 0 || jobs.Refines();
}
template <class Jobs> __device__ __forceinline__ bool RefinesFinish(const Jobs &, long) { return true; }

__device__ __forceinline__ void CopyState(model::TwinState &d, const model::TwinState &s) {
    const uint4 *a = reinterpret_cast<const uint4 *>(&s);
    uint4 *b = reinterpret_cast<uint4 *>(&d);
#pragma unroll 4
    for (int i = 0; i < static_cast<int>(sizeof(model::TwinState) / 16); ++i) b[i] = a[i];
}

constexpr int kQuads = static_cast<int>(sizeof(model::TwinState) / 16);

// The tick-start row of a lane (16-byte word k of lane l at tickStart[k * laneCount + l], so a warp's accesses coalesce).
__device__ __forceinline__ void LoadTickStart(model::TwinState &s, const LaneRows &rows, std::uint32_t lane) {
    const uint4 *t = reinterpret_cast<const uint4 *>(rows.tickStart) + lane;
    uint4 *x = reinterpret_cast<uint4 *>(&s);
#pragma unroll 4
    for (int k = 0; k < kQuads; ++k) x[k] = t[static_cast<std::size_t>(k) * rows.laneCount];
}

enum : std::uint8_t { kMain = 0, kReplay = 1, kProbe = 2, kTake = 3, kIdle = 4, kParked = 5, kSaved = 6 };

constexpr int kSliceQuads = 2;
constexpr std::uint32_t kNoJob = 0xFFFFFFFFu;
constexpr std::uint32_t kSlicePasses = 8u;   // a warp looks at the clock every so many passes (slicePasses; 1 where one may take milliseconds)

// One lane's schedule (the job, the tick, the substep, the finish bracket).
struct Lane {
    std::uint32_t job, ticks, t, control;
    const std::uint32_t *controls;
    std::uint32_t world;
    model::CarTickIn in;
    std::uint32_t n, i;       // substeps this tick, the next one
    float split, remaining;   // ForEachSubstepDt: n - 1 splits, then the remainder
    double elapsed;           // seconds of the tick's substeps done
    bool found;               // the completing substep is known: index fin, start offset startSeconds, duration
    std::uint32_t fin;
    double startSeconds;
    float duration;
    std::uint8_t mode;
    float probeH;
    FinishBracket bracket;   // race::TwRefineFinish
    // Jobs::kScripts: the substep in which the car touches the finish runs again once its time is known, and only then does
    // a script hear of it.
    bool refined;            // this substep's time has been looked for
    bool lowerValid;
    std::uint64_t lowerNs;
    LaneCounts counts;
};

// ---- parking: the parked groups by ticks left, kBuckets rings (bucket b: groups with min(kBuckets - 1, left / quantum) = b;
// one entry a group: base job, lane mask, (t << 16) | ticks left, seq = slot + 1 once written); the counters after the pool's:
// next[kRingCounters + 2b] head, next[kRingCounters + 2b + 1] tail ----
constexpr int kBuckets = 32;   // one a lane: the warp reads all the rings' counters at once
constexpr int kRingCounters = 4;
constexpr std::size_t kRingBytes = sizeof(unsigned) * (kRingCounters + 2 * kBuckets);   // the counters' bytes (16-byte multiple)
__device__ __forceinline__ unsigned Relaxed(const unsigned *p) { return *reinterpret_cast<const volatile unsigned *>(p); }
__device__ __forceinline__ unsigned BucketOf(unsigned left, unsigned quantum) { return min(static_cast<unsigned>(kBuckets - 1), left / quantum); }

// The non-empty rings (bit b: ring b). The whole warp.
__device__ __forceinline__ unsigned RingMask(const unsigned *next, unsigned laneId) {
    const unsigned *c = next + kRingCounters + 2u * laneId;
    const unsigned h = Relaxed(c), t = Relaxed(c + 1);
    return __ballot_sync(0xFFFFFFFFu, h < t);
}

// Ring b's head group's ticks left (0: the ring is empty). One lane.
__device__ __forceinline__ unsigned HeadLeft(const LaneRows &rows, const unsigned *next, unsigned b) {
    const unsigned *c = next + kRingCounters + 2u * b;
    const unsigned h = Relaxed(c);
    if (h >= Relaxed(c + 1)) return 0u;
    const uint4 *e = rows.queue + static_cast<std::size_t>(b) * rows.qcap + h % rows.qcap;
    while (Relaxed(&e->w) < h + 1u) {
    }
    __threadfence();
    return __ldcg(&e->z) & 0xFFFFu;
}

// Ring b's head group, taken (false: the ring is empty). One lane.
__device__ __forceinline__ bool PopGroup(const LaneRows &rows, unsigned *next, unsigned b, uint4 *out) {
    unsigned *c = next + kRingCounters + 2u * b;
    unsigned h = Relaxed(c);
    for (;;) {
        if (h >= Relaxed(c + 1)) return false;
        const unsigned seen = atomicCAS(c, h, h + 1u);
        if (seen == h) break;
        h = seen;
    }
    const uint4 *e = rows.queue + static_cast<std::size_t>(b) * rows.qcap + h % rows.qcap;
    while (Relaxed(&e->w) != h + 1u) {
    }
    __threadfence();
    *out = __ldcg(e);
    return true;
}

// A parked group into its ring (its lanes' rows written and fenced before). One lane.
__device__ __forceinline__ void PushGroup(const LaneRows &rows, unsigned *next, unsigned base, unsigned mask, unsigned t, unsigned left) {
    const unsigned b = BucketOf(left, rows.quantum);
    const unsigned slot = atomicAdd(next + kRingCounters + 2u * b + 1u, 1u);
    uint4 *e = rows.queue + static_cast<std::size_t>(b) * rows.qcap + slot % rows.qcap;
    __stcg(reinterpret_cast<uint2 *>(e), make_uint2(base, mask));
    __stcg(&e->z, (t << 16) | min(left, 0xFFFFu));
    __threadfence();
    *reinterpret_cast<volatile unsigned *>(&e->w) = slot + 1u;
}

}  // namespace lockstep

// The worlds' packs: an array in global memory (JobRef::world indexes it), or one world's packs a kernel parameter
// (__grid_constant__: their fields are constant-bank operands, not loads through a pointer).
__device__ __forceinline__ const DevPacks &PacksAt(const DevPacks *p, std::uint32_t world) { return p[world]; }
struct OnePack {
    const DevPacks *p;   // the kernel's __grid_constant__ parameter
};
__device__ __forceinline__ const DevPacks &PacksAt(const OnePack &o, std::uint32_t) { return *o.p; }

// The runner. packs: the worlds' packs (JobRef::world indexes it); next: the pool's counter, 0 at launch (every lane takes
// its first job from the pool); chunk: 0, warp batches: a warp whose lanes are all free takes the next jobs, one a
// lane (warp-mates stay on neighbouring jobs, alike when the pool is ordered longest first; a free lane waits for
// its warp-mates); 2..31, the same once that many lanes are free; 1, a lane takes the pool's next job alone; >= 32,
// a warp takes `chunk` consecutive jobs at a time and its lanes take them in order; clk: stage clocks
// (QueueStats::stageCycles' layout, per thread; null: none). kVerify (a check, slow): at every tick's end the whole
// tick again from the tick-start copy, as a finish's replay does, compared with the tick's state (LaneCounts::replayDiffer).
template <class Jobs, bool kBarrier, bool kVerify = false, class Packs = const DevPacks *>
__device__ void RunLanes(const Packs packs, Jobs &jobs, const LaneRows rows, unsigned *next, std::uint32_t chunk, unsigned long long *clk) {
    using namespace lockstep;
    const std::uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    model::TwinState s;
    GpuContacts contacts;
    NearKept kept;   // the triangles around the lane's car (tw_gpu_near.cuh)
    model::RespTick respTick, scratchTick;
    race::TwRaceEvents raceEv, scratchEv;
    Lane L;
    std::uint32_t lost = 0u;   // RunSubstep's counter (the job's share goes to LaneCounts)
    const bool refine = kVerify || RefinesFinish(jobs, 0);   // launch-uniform

    auto tickBegin = [&](model::TwinState &x, race::TwRaceEvents &ev, model::RespTick &rt) {   // TwinStages::TickBegin
        race::TwRaceEventsClear(ev);
        std::memset(&rt, 0, sizeof rt);
        const DevPacks &P = PacksAt(packs, L.world);
        if constexpr (Jobs::kScripts) {
            BeginScriptTick(jobs.Scripts(), lane, jobs.TickOf(L.job, L.t), L.control, jobs.InputsOf(L.job, L.t), x, L.in, ev, &lost);
            return;
        }
        if constexpr (Jobs::kClips)
            BeginClipTick<Jobs::kOnlySetups>(P, x, L.control, L.in, ev, &lost);
        else
            race::TwRaceTickBegin(*P.race, x, L.control, race::TwCtlRespawnField(L.control), x.tickMs + 10u, jobs.Car(P).restAbsorb, ev);
        const race::TwTickInputs ti = race::TwCtlPhysicsInputs(L.control);
        L.in.gas = ti.gas;
        L.in.brake = ti.brake;
        L.in.steer = ti.steer;
        L.in.tickMs = x.tickMs;
        if constexpr (Jobs::kClips && !Jobs::kOnlySetups) model::MissControls(x, L.in);
    };
    auto storeTickStart = [&]() {
        const uint4 *w = reinterpret_cast<const uint4 *>(&s);
        uint4 *t = reinterpret_cast<uint4 *>(rows.tickStart) + lane;
#pragma unroll 4
        for (int k = 0; k < kQuads; ++k) __stcs(t + static_cast<std::size_t>(k) * rows.laneCount, w[k]);
    };
    // A lane whose next tick is due (mode kMain, s: the state at the tick's start) starts it at one place of the loop, however it
    // came to it: one copy of this code, and the warp's lanes run it together.
    bool due = false;
    auto tickDue = [&]() {
        L.i = 0u;
        L.mode = kMain;
        due = true;
    };
    auto beginTick = [&]() {
        due = false;
        L.control = L.controls[L.t];
        if constexpr (!Jobs::kScripts)
            if (refine) storeTickStart();   // for a finish's replay
        tickBegin(s, raceEv, respTick);
        std::uint32_t n = step::FvSubstepCount(s, step::kTickDt);
        if (n == 0u) n = 1u;
        L.n = n;
        L.remaining = step::kTickDt;
        L.split = n > 1u ? step::kTickDt / tw::math::from_u32(n) : 0.0f;
        L.elapsed = 0.0;
        L.found = false;
        if constexpr (Jobs::kScripts) L.refined = L.lowerValid = false;
    };
    // job j (past the pool's end: the lane is idle; no ticks: done at once, the lane takes another)
    auto takeJob = [&](std::uint32_t j) {
        if (j >= jobs.count) {
            L.mode = kIdle;
            return;
        }
        const JobRef r = jobs.Job(j);
        if (r.ticks == 0u) {
            jobs.Done(j, 0u, LaneCounts{0u, 0u, 0u, 0u});
            L.mode = kTake;
            return;
        }
        L.job = j;
        L.world = r.world;
        L.controls = r.controls;
        L.ticks = r.ticks;
        L.t = 0u;
        L.counts = LaneCounts{0u, 0u, 0u, 0u};
        if constexpr (Jobs::kScripts) {
            BeginScripts(jobs.Scripts(), lane, PacksAt(packs, L.world), s);
            jobs.Begin(j, s);
        } else {
            CopyState(s, *r.start);
        }
        tickDue();
    };
    auto endTick = [&]() {   // the tick is over (TickEnd but for the clips done): the hook, then the next tick or job
        if constexpr (Jobs::kScripts) {
            if (L.found && L.lowerValid) race::TwStoreFinish(s, L.lowerNs);
            EndScriptTick(jobs.Scripts(), lane, s, respTick, raceEv, L.found);
        } else if constexpr (Jobs::kClips) {
            const DevPacks &P = PacksAt(packs, L.world);
            if constexpr (Jobs::kOnlySetups)
                model::RunRaceClips<true>(*P.clips, s, race::TwBodyRot(*P.race, s));
            else
                model::EndClipTick(*P.clips, s, race::TwBodyRot(*P.race, s));
        }
        const bool go = jobs.Tick(L.job, L.t, s, raceEv, respTick);
        ++L.t;
        if (go && L.t < L.ticks) {
            tickDue();
            return;
        }
        jobs.Done(L.job, L.t, L.counts);
        L.mode = kTake;
    };
    auto finishTick = [&](bool store, std::uint64_t lowerNs) {
        CopyState(s, rows.end[lane]);
        if (store) race::TwStoreFinish(s, lowerNs);
        endTick();
    };
    auto startProbes = [&]() {   // race::TwRefineFinish up to its first probe (s: the completing substep's start)
        CopyState(rows.finishStart[lane], s);
        const race::TwFinishSubstep sub{L.in.tickMs, L.startSeconds, L.duration};
        if (L.bracket.Begin(sub, &L.probeH))
            L.mode = kProbe;
        else
            finishTick(false, 0u);
    };

    // parking (rows.quantum != 0, chunk 0): a group of jobs (a warp's lanes, jobs base + lane) set aside at a tick's start when
    // waiting work has more ticks left, so that the batch's jobs end together instead of a last round on a few lanes
    auto parkLane = [&]() {   // a tick due: its start state, the schedule, the hook
        const std::uint32_t j = L.job, cap = rows.cap;
        const uint4 *w = reinterpret_cast<const uint4 *>(&s);
        uint4 *d = rows.park + j;
#pragma unroll 4
        for (int k = 0; k < kQuads; ++k) __stcg(d + static_cast<std::size_t>(k) * cap, w[k]);
        __stcg(d + static_cast<std::size_t>(kQuads) * cap, make_uint4(L.t, L.counts.substeps, L.counts.extra, L.counts.lost));
        jobs.Save(j, ParkSlot{d + static_cast<std::size_t>(kQuads + 1) * cap, cap});
        L.mode = kParked;
        due = false;
    };
    auto setJob = [&](std::uint32_t j) {
        const JobRef r = jobs.Ref(j);
        L.job = j;
        L.world = r.world;
        L.controls = r.controls;
        L.ticks = r.ticks;
    };
    auto resumeJob = [&](std::uint32_t j) {   // a parked job again, from its tick's start
        const std::uint32_t cap = rows.cap;
        setJob(j);
        uint4 *d = rows.park + j;
        uint4 *x = reinterpret_cast<uint4 *>(&s);
#pragma unroll 4
        for (int k = 0; k < kQuads; ++k) x[k] = __ldcg(d + static_cast<std::size_t>(k) * cap);
        const uint4 c = __ldcg(d + static_cast<std::size_t>(kQuads) * cap);
        L.t = c.x;
        L.counts = LaneCounts{c.y, c.z, c.w, 0u};
        jobs.Load(j, ParkSlot{d + static_cast<std::size_t>(kQuads + 1) * cap, cap});
        tickDue();
    };
    // parking only in a batch of at most rows.parkJobs jobs (a deeper batch's tail is short beside its span: parking costs more there,
    // offroad 32,768 x 8 in groups of 2 batches -3%)
    // (a script's car stays with its lane)
    const bool parkOn = !Jobs::kScripts && rows.quantum != 0u && chunk == 0u && !kVerify && !kBarrier && jobs.count <= rows.parkJobs;
    std::uint32_t tq = rows.quantum;   // warp-uniform: the tick at which the warp's group may park
    bool parking = false;              // warp-uniform: the group parks as its lanes reach tq

    const std::uint32_t laneId = threadIdx.x & 31u;
    std::uint32_t chunkNext = 0u, chunkEnd = 0u;   // the warp's chunk of jobs (chunk mode)
    const long long k0 = clock64();
    auto pushParked = [&](unsigned parked) {   // the warp's parked lanes into the rings (the whole warp)
        const unsigned left = __reduce_max_sync(0xFFFFFFFFu, L.mode == kParked ? L.ticks - L.t : 0u);
        const unsigned base = __shfl_sync(0xFFFFFFFFu, L.job - laneId, __ffs(parked) - 1);
        __threadfence();
        __syncwarp();
        if (laneId == 0u) PushGroup(rows, next, base, parked, tq, left);
    };
    L.mode = kTake;   // the first job from the pool too: lanes take jobs in the order they start (a block that starts late, behind
                      // another kernel's blocks, takes what is left then)
    // slices
    bool slices = false, stopping = false;   // warp-uniform: the launch's time is over, the lanes stop at their next ticks
    std::uint32_t passes = 0u;
    unsigned long long sliceStart = 0ull;    // lane 0's (0: the warp found no work)
    if constexpr (Jobs::kSlices) {
        slices = rows.sliceTime != 0ull && chunk == 0u && !kBarrier;
        if (slices) {
            constexpr unsigned kAll = 0xFFFFFFFFu;
            const uint4 held = rows.launch != 0u ? __ldcg(rows.slice + lane) : make_uint4(kNoJob, 0u, 0u, 0u);
            const unsigned holds = __ballot_sync(kAll, held.x != kNoJob);
            const unsigned rings = parkOn ? RingMask(next, laneId) : 0u;
            if (laneId == 0u && (holds != 0u || rings != 0u || Relaxed(next) < jobs.count)) {
                const unsigned long long now = GlobalTimer();
                const unsigned long long first = atomicCAS(&rows.words->start, 0ull, now);
                sliceStart = first != 0ull ? first : now;
                stopping = now > sliceStart && now - sliceStart >= rows.sliceTime;   // a block that started after the others' time
                if (stopping) *reinterpret_cast<volatile unsigned long long *>(&rows.words->open) = 1ull;
            }
            if (__any_sync(kAll, stopping)) {   // (what the warp's lanes hold stays held)
                if (rows.launch == 0u) __stcg(rows.slice + lane, held);
                return;
            }
            if (holds != 0u) {
                tq = __shfl_sync(kAll, held.z, __ffs(holds) - 1);
                if (held.x != kNoJob) {
                    const uint4 *d = rows.slice + lane;
                    setJob(held.x);
                    LoadTickStart(s, rows, lane);
                    const uint4 c = __ldcg(d + rows.laneCount);
                    L.t = held.y;
                    L.counts = LaneCounts{c.x, c.y, held.w, 0u};
                    jobs.Load(held.x, ParkSlot{rows.slice + static_cast<std::size_t>(kSliceQuads) * rows.laneCount + lane, rows.laneCount});
                    tickDue();
                }
            }
        }
    }
    for (;;) {
        if constexpr (Jobs::kSlices) {
            if (slices) {
                constexpr unsigned kAll = 0xFFFFFFFFu;
                if (!stopping && ++passes % rows.slicePasses == 0u)
                    stopping = __any_sync(kAll, laneId == 0u && GlobalTimer() - sliceStart >= rows.sliceTime) != 0;
                if (stopping) {
                    if (due) {
                        if (parking) {
                            parkLane();   // with its warp-mates parked before
                        } else {
                            storeTickStart();
                            uint4 *d = rows.slice + lane;
                            __stcg(d, make_uint4(L.job, L.t, tq, L.counts.lost));
                            __stcg(d + rows.laneCount, make_uint4(L.counts.substeps, L.counts.extra, 0u, 0u));
                            jobs.Save(L.job, ParkSlot{rows.slice + static_cast<std::size_t>(kSliceQuads) * rows.laneCount + lane, rows.laneCount});
                            L.mode = kSaved;
                            due = false;
                        }
                    }
                    if (!__any_sync(kAll, L.mode < kTake)) break;
                }
            }
        }
        // lanes whose job is over take the next one
        if (stopping) {
        } else if (parkOn) {
            constexpr unsigned kAll = 0xFFFFFFFFu;
            if (__ballot_sync(kAll, due && L.t >= tq) != 0u) {
                if (!parking) {   // park if waiting work has more ticks left than the group (by the margin): a parked group, or
                    // the pool's next jobs once the pool is down to its last rounds (poolWindow jobs; a deep pool's jobs start as
                    // the groups that run end: parking for them is churn)
                    const unsigned left = __reduce_max_sync(kAll, L.mode < kTake ? L.ticks - L.t : 0u);
                    const unsigned rings = RingMask(next, laneId);
                    unsigned wait = 0u;
                    if (laneId == 0u) {
                        const unsigned n = Relaxed(next);
                        wait = n < jobs.count && jobs.count - n <= rows.poolWindow ? jobs.Ticks(n) : 0u;
                        if (rings != 0u) wait = max(wait, HeadLeft(rows, next, 31u - __clz(rings)));
                    }
                    wait = __shfl_sync(kAll, wait, 0);
                    parking = wait > left + max(rows.margin, left >> rows.marginShift);
                    if (!parking) tq += rows.quantum;
                }
                if (parking && due && L.t >= tq) parkLane();
            }
            if (__ballot_sync(kAll, L.mode < kTake) == 0u) {   // every lane free: the group parks, the warp takes the waiting work
                const unsigned parked = __ballot_sync(kAll, L.mode == kParked);
                if (parked != 0u) pushParked(parked);
                // the waiting work with the most ticks left: the pool's next 32 jobs or the ring's head group
                uint4 g = make_uint4(0u, 0u, 0u, 0u);
                unsigned kind = 0u;   // 0 none, 1 the pool's jobs g.x.., 2 the ring's group g
                for (unsigned rings = RingMask(next, laneId);; rings = RingMask(next, laneId)) {
                    if (laneId == 0u) {
                        const unsigned n = Relaxed(next);
                        const unsigned poolLeft = n < jobs.count ? jobs.Ticks(n) : 0u;
                        const unsigned top = rings != 0u ? 31u - __clz(rings) : 0u;
                        if (rings != 0u && HeadLeft(rows, next, top) > poolLeft && PopGroup(rows, next, top, &g)) kind = 2u;
                        if (kind == 0u && n < jobs.count) {
                            g.x = atomicAdd(next, 32u);
                            if (g.x < jobs.count) kind = 1u;
                        }
                        if (kind == 0u && rings != 0u && PopGroup(rows, next, top, &g)) kind = 2u;
                        if (kind == 0u && rings != 0u) kind = 3u;   // the top ring emptied meanwhile: look again
                    }
                    kind = __shfl_sync(kAll, kind, 0);
                    if (kind != 3u) break;
                    kind = 0u;
                }
                g.x = __shfl_sync(kAll, g.x, 0);
                g.y = __shfl_sync(kAll, g.y, 0);
                g.z = __shfl_sync(kAll, g.z, 0);
                parking = false;
                if (kind == 1u) {
                    tq = rows.quantum;
                    takeJob(g.x + laneId);
                } else if (kind == 2u) {
                    tq = (g.z >> 16) + rows.quantum;
                    if (((g.y >> laneId) & 1u) != 0u)
                        resumeJob(g.x + laneId);
                    else
                        L.mode = kIdle;
                } else {
                    L.mode = kIdle;
                }
            }
        } else if (chunk == 1u) {
            while (L.mode == kTake) takeJob(atomicAdd(next, 1u));
        } else if (chunk < 32u) {   // warp batches: once all its lanes (or `chunk` of them) are free, they take the next jobs
            const unsigned busy = __ballot_sync(0xFFFFFFFFu, L.mode < kTake), take = __ballot_sync(0xFFFFFFFFu, L.mode == kTake);
            if (take != 0u && (busy == 0u || (chunk != 0u && static_cast<std::uint32_t>(__popc(take)) >= chunk))) {
                const int leader = __ffs(take) - 1;
                std::uint32_t base = 0u;
                if (static_cast<int>(laneId) == leader) base = atomicAdd(next, static_cast<unsigned>(__popc(take)));
                base = __shfl_sync(0xFFFFFFFFu, base, leader);
                if (L.mode == kTake) takeJob(base + static_cast<std::uint32_t>(__popc(take & ((1u << laneId) - 1u))));
            }
        } else {
            for (unsigned need = __ballot_sync(0xFFFFFFFFu, L.mode == kTake); need != 0u; need = __ballot_sync(0xFFFFFFFFu, L.mode == kTake)) {
                if (chunkNext == chunkEnd) {
                    std::uint32_t base = 0u;
                    if (laneId == 0u) base = atomicAdd(next, chunk);
                    base = __shfl_sync(0xFFFFFFFFu, base, 0);
                    chunkNext = base;
                    chunkEnd = base + chunk;
                }
                const std::uint32_t avail = chunkEnd - chunkNext, rank = __popc(need & ((1u << laneId) - 1u));
                if (L.mode == kTake && rank < avail) takeJob(chunkNext + rank);
                chunkNext += min(avail, static_cast<std::uint32_t>(__popc(need)));
            }
        }
        const bool live = L.mode < kTake;   // kTake: a warp batch's lane waiting for its warp-mates
        if (kBarrier) {
            if (__syncthreads_or(L.mode != kIdle) == 0) break;
            if (!live) continue;
        } else if (chunk != 1u) {
            if (!__any_sync(0xFFFFFFFFu, L.mode != kIdle)) break;
            if (!live) continue;
        } else if (!live) {
            break;
        }
        if (due) {
            const long long b0 = clock64();
            beginTick();
            if (clk != nullptr) clk[3] += static_cast<unsigned long long>(clock64() - b0);
        }
        // ---- the pass: one substep ----
        const std::uint8_t mode = L.mode;
        const bool main = mode == kMain;
        const float h = main ? (L.i + 1u < L.n ? L.split : L.remaining) : mode == kReplay ? L.split : L.probeH;
        if (mode == kProbe) {   // a probe: fresh stage state (TickEnd's probe)
            scratchEv = race::TwRaceEvents{};
            scratchTick = model::RespTick{};
        }
        const bool track = main && !L.found && !s.raceCompleted;
        const long long c0 = clock64();
        const std::uint32_t lost0 = lost;
        const DevPacks &P = PacksAt(packs, L.world);
        if constexpr (Jobs::kScripts) {
            if (!main) {
                ++L.counts.extra;
                const bool touches = TouchesFinish(jobs.Scripts(), lane, s, L.in, h, contacts, &lost);
                L.counts.lost += lost - lost0;
                CopyState(s, rows.finishStart[lane]);
                if (!L.bracket.Next(touches, &L.probeH)) {
                    L.lowerValid = L.bracket.Valid();
                    L.lowerNs = L.lowerValid ? L.bracket.LowerNs() : 0u;
                    L.mode = kMain;
                }
                continue;
            }
            if (track) CopyState(rows.finishStart[lane], s);
            if (!ScriptSubstep(jobs.Scripts(), lane, s, L.in, h, track && !L.refined, respTick, raceEv, contacts, &lost)) {
                CopyState(s, rows.finishStart[lane]);
                L.counts.lost += lost - lost0;
                L.refined = true;
                L.lowerValid = false;
                if (L.bracket.Begin(race::TwFinishSubstep{L.in.tickMs, L.elapsed, h}, &L.probeH)) L.mode = kProbe;
                continue;
            }
            L.refined = false;
        } else if constexpr (Jobs::kClips)   // the lanes' cars differ: their constants from global memory, the stages' modules
            RunSubstepK<false, true, Jobs::kOnlySetups>(P, CarOf(P, s), s, L.in, h, main ? respTick : scratchTick, main ? raceEv : scratchEv, contacts, &lost,
                               main ? clk : nullptr, &kept);
        else
            RunSubstepK<kInlineStages>(P, jobs.Car(P), s, L.in, h, main ? respTick : scratchTick, main ? raceEv : scratchEv, contacts,
                                       &lost, main ? clk : nullptr, &kept);
        const long long c1 = clock64();
        if (clk != nullptr) clk[5] += static_cast<unsigned long long>(c1 - c0);
        L.counts.lost += lost - lost0;
        // ---- between passes ----
        if (main) {
            ++L.counts.substeps;
            if (track && s.raceCompleted) {
                L.found = true;
                L.fin = L.i;
                L.startSeconds = L.elapsed;
                L.duration = h;
            }
            L.elapsed += static_cast<double>(h);
            if (L.i + 1u < L.n) L.remaining = L.remaining - L.split;
            ++L.i;
            if (kVerify && L.i == L.n) {   // the finish replay's path on every tick: the tick again from its start copy
                CopyState(rows.end[lane], s);
                LoadTickStart(s, rows, lane);
                const model::CarTickIn in = L.in;
                tickBegin(s, scratchEv, scratchTick);
                float rem = step::kTickDt;
                for (std::uint32_t k = 0; k < L.n; ++k) {
                    const float hk = k + 1u < L.n ? L.split : rem;
                    RunSubstep<false, Jobs::kClips, Jobs::kOnlySetups>(PacksAt(packs, L.world), s, L.in, hk, scratchTick, scratchEv, contacts, &lost, nullptr);
                    if (k + 1u < L.n) rem = rem - L.split;
                }
                L.in = in;
                const std::uint32_t *a = reinterpret_cast<const std::uint32_t *>(&s);
                const std::uint32_t *b = reinterpret_cast<const std::uint32_t *>(&rows.end[lane]);
                std::uint32_t d = 0u;
                for (int k = 0; k < kWords; ++k) d |= a[k] ^ b[k];
                if (d != 0u) ++L.counts.replayDiffer;
                CopyState(s, rows.end[lane]);
            }
            if (L.i == L.n) {
                if (Jobs::kScripts || raceEv.raceCompleted == 0u || !L.found || !refine) {
                    const long long e0 = clock64();
                    if constexpr (Jobs::kClips && !Jobs::kOnlySetups && !Jobs::kScripts)
                        if (raceEv.raceCompleted != 0u && !L.found) FinishAtTickStart(s);
                    endTick();
                    if (clk != nullptr) clk[3] += static_cast<unsigned long long>(clock64() - e0);
                } else {   // TickEnd (R4.2): the completing substep's start state again, then the bracket's probes
                    const long long f0 = clock64();
                    CopyState(rows.end[lane], s);
                    LoadTickStart(s, rows, lane);
                    const model::CarTickIn in = L.in;
                    tickBegin(s, scratchEv, scratchTick);
                    L.in = in;
                    if (L.fin == 0u) {
                        startProbes();
                    } else {
                        L.mode = kReplay;
                        L.i = 0u;
                    }
                    if (clk != nullptr) clk[4] += static_cast<unsigned long long>(clock64() - f0);
                }
            }
        } else if (mode == kReplay) {
            ++L.counts.extra;
            if (++L.i == L.fin) startProbes();
        } else {
            ++L.counts.extra;
            if (L.bracket.Next(s.raceCompleted != 0u, &L.probeH))
                CopyState(s, rows.finishStart[lane]);
            else
                finishTick(L.bracket.Valid(), L.bracket.LowerNs());
        }
    }
    if constexpr (Jobs::kSlices) {
        if (slices) {
            constexpr unsigned kAll = 0xFFFFFFFFu;
            if (L.mode != kSaved) __stcg(rows.slice + lane, make_uint4(kNoJob, 0u, 0u, 0u));
            if (stopping) {
                const unsigned parked = __ballot_sync(kAll, L.mode == kParked), saved = __ballot_sync(kAll, L.mode == kSaved);
                if (parked != 0u) pushParked(parked);
                const unsigned rings = parkOn ? RingMask(next, laneId) : 0u;
                if (laneId == 0u && (parked != 0u || saved != 0u || rings != 0u || Relaxed(next) < jobs.count))
                    *reinterpret_cast<volatile unsigned long long *>(&rows.words->open) = 1ull;
            }
            if (laneId == 0u && sliceStart != 0ull) {
                atomicMax(&rows.words->longest, GlobalTimer() - sliceStart);
                atomicMax(&rows.words->ran, static_cast<unsigned long long>(rows.launch) + 1ull);
            }
        }
    }
    if (clk != nullptr) clk[6] += static_cast<unsigned long long>(clock64() - k0);
}

}  // namespace tw::gpu::dev

namespace tw::gpu {

// Host: a lane runner kernel's lanes (as many as the GPU holds at once, at most the jobs rounded up to a block, or
// `maxLanes`), their rows and the pool's counter. Before each launch: ResetPool; launch <<<blocks, threads>>> with
// Rows() and Next(). Parking (PreparePark, quantum != 0): the parked jobs' rows for up to `jobs` jobs and the ring.
struct LaneSpace {
    DevBuffer tickStart, end, finishStart, next, park, slice;
    unsigned long long sliceTime = 0ull;   // PrepareSlices
    std::uint32_t blocks = 0u, threads = 0u, lanes = 0u;
    std::uint32_t held = 0u;   // the blocks that the device runs at once
    std::uint32_t cap = 0u, qcap = 0u, quantum = 0u, margin = 0u, marginShift = 31u, windowRounds = 2u, jobRounds = ~0u;

    template <class Kernel>
    bool Prepare(Kernel kernel, std::uint32_t threadsPerBlock, std::size_t jobs, std::size_t maxLanes, std::string *error) {
        int device = 0, sms = 0, perSm = 0;
        if (!Check(cudaGetDevice(&device), "cudaGetDevice", error) ||
            !Check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "cudaDeviceGetAttribute", error) ||
            !Check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, kernel, static_cast<int>(threadsPerBlock), 0), "occupancy", error))
            return false;
        if (perSm <= 0 && jobs > 0u) {   // the kernel does not fit an SM of this GPU at this block size
            cudaFuncAttributes a{};
            cudaFuncGetAttributes(&a, kernel);
            if (error != nullptr) {
                *error = "lane kernel: no block of " + std::to_string(threadsPerBlock) + " threads fits on this GPU (" +
                         std::to_string(a.numRegs) + " registers and " + std::to_string(a.localSizeBytes) +
                         " bytes of local memory a thread, " + std::to_string(a.sharedSizeBytes) + " bytes of shared memory a block)";
            }
            return false;
        }
        std::size_t want = static_cast<std::size_t>(sms) * static_cast<std::size_t>(perSm) * threadsPerBlock;
        held = static_cast<std::uint32_t>(sms) * static_cast<std::uint32_t>(perSm);
        if (maxLanes > 0u && maxLanes < want) want = maxLanes;
        const std::size_t most = (jobs + threadsPerBlock - 1u) / threadsPerBlock * threadsPerBlock;
        if (most < want) want = most;
        threads = threadsPerBlock;
        blocks = static_cast<std::uint32_t>((want + threads - 1u) / threads);
        const std::uint32_t all = blocks * threads;
        const std::size_t bytes = sizeof(model::TwinState) * all;
        return GrowCapacity(lanes, all, [&] {
            return all == 0u ||
                   ((tickStart.bytes == bytes || tickStart.Alloc(bytes, error)) && (end.bytes == bytes || end.Alloc(bytes, error)) &&
                    (finishStart.bytes == bytes || finishStart.Alloc(bytes, error)) && (next.bytes != 0u || next.Alloc(16u, error)));
        });
    }
    // Parking with `quantum` ticks (0: none) and a `margin` in ticks for up to `jobs` jobs, the hook's words `hookQuads` (after
    // Prepare).
    bool PreparePark(std::size_t jobs, int hookQuads, std::uint32_t q, std::uint32_t m, std::uint32_t shift, std::uint32_t rounds,
                     std::uint32_t maxRounds, std::string *error) {
        quantum = q;
        margin = m;
        marginShift = shift;
        windowRounds = rounds;
        jobRounds = maxRounds;
        if (q == 0u || jobs == 0u) return true;
        if (maxRounds < 0xFFFFu) jobs = std::min<std::size_t>(jobs, static_cast<std::size_t>(maxRounds) * lanes);   // no parking past it
        if (jobs > cap) {
            const std::uint32_t rows = static_cast<std::uint32_t>((jobs + 31u) / 32u * 32u);
            qcap = rows / 32u + 2u;   // a group is in at most one ring at a time
            return GrowCapacity(cap, rows, [&] {
                return park.Alloc(sizeof(uint4) * (static_cast<std::size_t>(dev::lockstep::kQuads + 1 + hookQuads) * rows), error) &&
                       next.Alloc(RingBytes(), error);
            });
        }
        return true;
    }
    // A batch in launches of about `time` (GlobalTimer's units; 0: in one), the hook's words `hookQuads` (after Prepare).
    bool PrepareSlices(int hookQuads, unsigned long long time, std::string *error) {
        sliceTime = time;
        const std::size_t bytes = sizeof(uint4) * static_cast<std::size_t>(dev::lockstep::kSliceQuads + hookQuads) * lanes;
        return time == 0ull || slice.bytes == bytes || slice.Alloc(bytes, error);
    }
    // launch, words: a batch in slices, its launch (0: the first) and its words
    dev::LaneRows Rows(std::uint32_t launch = 0u, dev::SliceWords *words = nullptr, std::uint32_t slicePasses = dev::lockstep::kSlicePasses) const {
        const bool on = quantum != 0u && cap != 0u;
        return dev::LaneRows{static_cast<std::uint32_t *>(tickStart.ptr), static_cast<model::TwinState *>(end.ptr),
                             static_cast<model::TwinState *>(finishStart.ptr), lanes,
                             on ? static_cast<uint4 *>(park.ptr) : nullptr,
                             on ? reinterpret_cast<uint4 *>(static_cast<unsigned char *>(next.ptr) + dev::lockstep::kRingBytes) : nullptr, cap, qcap,
                             on ? quantum : 0u, margin, marginShift, windowRounds * lanes,
                             jobRounds >= 0xFFFFu ? cap : std::min(cap, jobRounds * lanes),
                             static_cast<uint4 *>(slice.ptr), words, words != nullptr ? sliceTime : 0ull, launch, slicePasses};
    }
    unsigned *Next() const { return static_cast<unsigned *>(next.ptr); }
    std::size_t RingBytes() const { return dev::lockstep::kRingBytes + sizeof(uint4) * dev::lockstep::kBuckets * qcap; }
    bool ResetPool(cudaStream_t stream, std::string *error) {   // the pool starts at job 0 (and the parked groups' ring empty)
        const std::size_t bytes = quantum != 0u && cap != 0u ? RingBytes() : sizeof(unsigned);
        return Check(cudaMemsetAsync(next.ptr, 0, bytes, stream), "pool reset", error);
    }
};

}  // namespace tw::gpu

#endif
