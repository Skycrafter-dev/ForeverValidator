// Twin GPU engine: the cars on a map with scripts (tw_gpu_scripts.cuh). fv/twin_script_physics.cpp is the processor's.
#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include "../fv/twin_script_car.cuh"
#include "tw_gpu_moving.cuh"
#include "tw_gpu_packs.cuh"
#include "tw_gpu_scripts.cuh"
#include "tw_gpu_shapes.h"
#include "tw_gpu_stages.cuh"

namespace tw::gpu {

// The map, on the device.
struct ScriptsG {
    scripts::ScriptMap map;
    const scripts::CudaCandidatePhysicsState *start;   // every candidate's
    const std::uint32_t *startWords;
    std::uint32_t startWordCount;
    collide::CarShapes shapes;                     // the car's before any script
    const scripts::CudaControlTick *ticks;             // the session's timeline
    const model::CarForceConsts *numbers;          // the car's at the start, but for the last member (kCarNumbersBytes)
};

namespace dev {
namespace {

// A lane's car. In the thread's own memory (ScriptRun::mine) or first in the lane's place of ScriptRun::lanes, where it is
// otherwise between two launches. There the car's own numbers follow it, and the scripts' words these.
struct alignas(64) ScriptLane {
    static constexpr std::uint32_t kStackWords = 1024u, kMemoryWords = 1024u;   // of scripts that have them at hand (AtHand)
    scripts::Run run;
    scripts::ScriptCar car;
    race::TwRaceMap race;            // of the car's own: TwinState::placedRot
    model::TwinRaceClips clips;
    CarShapesG shapes;
    model::TwinState afterStep;
    std::uint32_t respawnsAfterStep;
    std::uint32_t completed;         // the race, as the tick began
    std::uint32_t ownNumbers;        // the car's numbers are not those of the start any more
    const model::CarForceConsts *numbers;   // where they are
    const DevPacks *packs;           // the kernel's
#if TW_GPU_SCRIPTS_AT_HAND
    std::uint32_t memory[scripts::CudaRaceScriptPlaces::Memory + kMemoryWords];
    std::uint32_t stack[kStackWords];   // (nothing of it lasts from one event to the next)
#endif
};
#if TW_GPU_SCRIPTS_AT_HAND
static_assert(sizeof(ScriptLane) <= kScriptLaneRoom, "kScriptLaneRoom");
constexpr std::size_t kSavedBytes = offsetof(ScriptLane, stack);
#endif
constexpr std::size_t kNumbersRoom = (scripts::kCarNumbersBytes + 63u) / 64u * 64u;

__device__ __forceinline__ unsigned char *PlaceOf(const ScriptRun &run, std::uint32_t lane) { return run.lanes + static_cast<std::size_t>(lane) * run.laneBytes; }
__device__ __forceinline__ ScriptLane &LaneOf(const ScriptRun &run, std::uint32_t lane) {
    return *reinterpret_cast<ScriptLane *>(run.mine != nullptr ? static_cast<unsigned char *>(run.mine) : PlaceOf(run, lane));
}
__device__ __forceinline__ model::CarForceConsts &NumbersOf(const ScriptRun &run, std::uint32_t lane) {
    return *reinterpret_cast<model::CarForceConsts *>(PlaceOf(run, lane) + sizeof(ScriptLane));
}
__device__ __forceinline__ std::uint32_t *WordsOf(const ScriptRun &run, std::uint32_t lane) {
    return reinterpret_cast<std::uint32_t *>(PlaceOf(run, lane) + sizeof(ScriptLane) + kNumbersRoom);
}
__device__ __forceinline__ const CarShapesG &ShapesIn(const scripts::ScriptMap &map, const ScriptLane &l) {
    return map.changesShapes != 0u ? l.shapes : l.packs->w.car;
}

__device__ __forceinline__ void CopyQuads(void *to, const void *from, std::size_t bytes) {
    uint4 *const d = static_cast<uint4 *>(to);
    const uint4 *const s = static_cast<const uint4 *>(from);
    const std::uint32_t n = static_cast<std::uint32_t>((bytes + 15u) / 16u);
#pragma unroll 8
    for (std::uint32_t i = 0u; i < n; ++i) d[i] = s[i];
}

// What in the lane points into it, or to what the launch has.
__device__ void Attach(const ScriptRun &run, std::uint32_t lane, const DevPacks &packs, ScriptLane &l) {
    const scripts::ScriptMap &map = run.map->map;
    l.packs = &packs;
    l.numbers = l.ownNumbers != 0u ? &NumbersOf(run, lane) : run.map->numbers;
    l.clips.cars = l.numbers;
    l.race.spawns = &l.car.place;
    l.run.candidate = &l.car.state;
#if TW_GPU_SCRIPTS_AT_HAND
    if (map.places.memoryWords <= ScriptLane::kMemoryWords) {
        l.run.state = reinterpret_cast<decltype(l.run.state)>(l.memory);
        l.run.memory = l.memory + scripts::CudaRaceScriptPlaces::Memory;
    }
    if (map.places.stackWords <= ScriptLane::kStackWords) l.run.stack = l.stack;
#else
    (void)map;
#endif
}

// The car's numbers as the scripts have left them: a copy of its own once they are not the start's.
struct LaneNumbers {
    const ScriptRun &run;
    std::uint32_t lane;
    ScriptLane &l;

    __device__ const model::CarForceConsts &Now() const { return *l.numbers; }
    __device__ __noinline__ void Make(const scripts::ScriptMap &map, const scripts::Run &, scripts::ScriptCar &) {
        if (scripts::Made(map, l.run, l.car, *l.numbers)) {
            l.car.changed = 0u;
            return;
        }
        model::CarForceConsts &own = NumbersOf(run, lane);
        if (l.ownNumbers == 0u) {
            CopyQuads(&own, l.numbers, scripts::kCarNumbersBytes);
            l.ownNumbers = 1u;
            l.numbers = l.clips.cars = &own;
        }
        scripts::MakeCar(map, l.run, l.car, own);
        if (map.changesShapes != 0u) ShapesOf(l.car.shapes, l.shapes);
    }
};

struct Places {
    static constexpr bool kChanges = true;
    const scripts::Run &run;
    const scripts::ScriptMap &map;

    __device__ moving::BlockNow Find(std::uint32_t peerId, bool trigger, GmIso4 *location) const {
        scripts::Run::BlockPlace place;
        if (!run.FindBlock(trigger ? map.actorOfTrigger[peerId] : peerId - 1u, place)) return moving::BlockNow::AsMade;
        if (!place.collides) return moving::BlockNow::Gone;
        if (!place.moved) return moving::BlockNow::AsMade;
        *location = place.location;
        return moving::BlockNow::Placed;
    }
    __device__ moving::BlockNow operator()(const model::MovingSurface &f, GmIso4 *location) const {
        return Find(f.peerId, (f.flags & model::kRespTrigger) != 0u, location);
    }
};
struct TakenAway {
    static constexpr bool kChanges = true;
    const Places *places;

    template <class Record>
    __device__ bool operator()(const Record &r) const {
        GmIso4 location;
        return places->Find(r.peerId, (r.flags & model::kRespTrigger) != 0u, &location) == moving::BlockNow::Gone;
    }
};

// The car against the blocks where the scripts have them (MovingCollision::DetectNear). False: none is near.
__device__ __noinline__ bool DetectPlaced(const DevWorld &w, const scripts::ScriptMap &map, const ScriptLane &l, const CarShapesG &shapes,
                                          const model::TwinState &s, const model::M3 &R, bool anyway, GpuContacts &out) {
    const model::MovingBlocks &blocks = *l.clips.blocks;
    moving::Shape car[8];
    moving::Near near[kNear];
    std::uint32_t lost = 0u;
    const Places places{l.run, map};
    const int count = FindNear(blocks, shapes, s, R, false, car, near, &lost, places);
    if (count == 0 && !anyway) return false;
    moving::Detect<kPending>(blocks, near, count, car, Still<TakenAway>{w, TakenAway{&places}}, &out, &lost);
    out.rawLost = lost;
    return true;
}

__device__ void DetectNow(const scripts::ScriptMap &map, const ScriptLane &l, const model::TwinState &s, const model::M3 &R, GpuContacts &out) {
    const DevWorld &w = l.packs->w;
    const CarShapesG &shapes = ShapesIn(map, l);
    const bool placed = l.clips.blocks != nullptr && map.configuration->scripts.changesBlocks != 0u;
    if (placed) {
        if (DetectPlaced(w, map, l, shapes, s, R, false, out)) return;
    } else if (l.clips.blocks != nullptr && DetectMoving(w, *l.clips.blocks, shapes, s, R, out)) {
        return;
    }
    if (map.changesShapes != 0u) DetectSized(w, shapes, s.pos, R, s.absorb, out);
    else DetectAt(w, s.pos, R, s.absorb, out);
    if (!placed) return;
    // A block that a script took away is still in the package: MovingCollision::TouchesGone.
    bool gone = out.overflow;
    const Places places{l.run, map};
    const TakenAway taken{&places};
    for (int i = 0; i < out.n && !gone; ++i) gone = taken(out.c[i]);
    if (gone) DetectPlaced(w, map, l, shapes, s, R, true, out);
}

// Forces, integration and collision of a substep; Rw: the body's turn at its start, R: at its end.
__device__ void MoveCar(const ScriptRun &run, ScriptLane &l, model::TwinState &s, const model::CarTickIn &in, float h, model::M3 &Rw, model::M3 &R,
                        GpuContacts &contacts, std::uint32_t *lost) {
    const scripts::ScriptMap &map = run.map->map;
    model::CarForceOut f;
    ForcesIntegrateOf(*l.numbers, map.cars[l.run.setup].fakeTextureRed, l.packs->water, l.race, s, in, h, f);
    scripts::Shift(l.car.state.body.current.linearCorrectionSpeed, h, s);
    std::memcpy(&Rw, f.poseRot, sizeof Rw);
    R = race::TwBodyRot(l.race, s);
    DetectNow(map, l, s, R, contacts);
    *lost += contacts.rawLost;
}

__device__ race::TwTriggerHit HitOf(const model::RespContact &c) { return {static_cast<std::uint16_t>(c.peerId), c.shape, 0u}; }

}  // namespace

__device__ void BeginScripts(const ScriptRun &run, std::uint32_t lane, const DevPacks &packs, model::TwinState &s) {
    const ScriptsG &g = *run.map;
    const scripts::ScriptMap &map = g.map;
    ScriptLane &l = LaneOf(run, lane);
    std::memset(static_cast<void *>(&l.car), 0, sizeof l.car);
    l.car.state = *g.start;
    l.car.takenSetup = scripts::kNothing;
    l.car.shapes = g.shapes;
    l.race = *packs.race;
    l.race.spawnCount = 1u;
    l.clips = *packs.clips;
    l.clips.carCount = 1u;
    l.clips.models = nullptr;
    l.clips.shapes = nullptr;   // (ShapesIn)
    l.clips.scales = nullptr;   // (ScriptedCar::scale)
    l.clips.magnets = 0u;
    l.run = scripts::exact::race_scripts::Open(l.car.state, map.configuration, map.scene, map.places, WordsOf(run, lane));
    l.ownNumbers = 1u;
    Attach(run, lane, packs, l);
    std::uint32_t *const words = reinterpret_cast<std::uint32_t *>(l.run.state);   // (the memory is behind the state)
    for (std::uint32_t i = 0u; i < g.startWordCount; ++i) words[i] = g.startWords[i];
    scripts::exact::race_scripts::Restore(l.run);
    // The numbers from the setup's; those of the start, which every lane reads, if they are the same.
    model::CarForceConsts &own = NumbersOf(run, lane);
    scripts::MakeCar(map, l.run, l.car, own);
    if (map.changesShapes != 0u) ShapesOf(l.car.shapes, l.shapes);
    {
        const std::uint32_t *const mine = reinterpret_cast<const std::uint32_t *>(&own), *const start = reinterpret_cast<const std::uint32_t *>(g.numbers);
        std::uint32_t differs = 0u;
#pragma unroll 8
        for (std::uint32_t i = 0u; i < scripts::kCarNumbersBytes / 4u; ++i) differs |= mine[i] ^ start[i];
        if (differs == 0u) {
            l.ownNumbers = 0u;
            l.numbers = l.clips.cars = g.numbers;
        }
    }
    s = model::TwinState{};
    scripts::GiveState(l.car, *l.numbers, s);
    s.tickMs = l.car.state.world.tickTimeMs;
    s.raceClips.raceStarted = l.car.state.raceClips.raceStarted;
    s.acceptedEvents = static_cast<std::uint16_t>(l.car.state.race.progress.totalCheckpointEventCount);
    if (l.clips.blocks != nullptr) s.raceClips.blockTicks = model::BlockTicksOf(*l.clips.blocks, l.car.state.raceClips.blockClockMs);
}

__device__ void BeginScriptTick(const ScriptRun &run, std::uint32_t lane, std::uint32_t tick, std::uint32_t control, std::uint32_t inputs,
                                model::TwinState &s, model::CarTickIn &in, race::TwRaceEvents &ev, std::uint32_t *lost) {
    const ScriptsG &g = *run.map;
    ScriptLane &l = LaneOf(run, lane);
    l.completed = l.car.state.race.progress.raceCompleted ? 1u : 0u;
    scripts::CudaControlTick now = g.ticks[tick];
    now.controls.lowSpeedGateA = race::TwCtlGas(control);
    now.controls.lowSpeedGateB = race::TwCtlBrake(control);
    now.controls.steering = race::TwCtlSteer(control);
    ReplayScriptInputs heard{};
    ReplayScriptInput *const list = reinterpret_cast<ReplayScriptInput *>(&heard.inputs);
    const std::uint32_t count = inputs & 15u;
    for (std::uint32_t i = 0u; i < count; ++i) {
        const ScriptInput &input = run.inputs[(inputs >> 4) + i];
        list[i].kind = static_cast<ReplayScriptInputKind>(input.kind);
        list[i].value = input.value;
    }
    heard.count = count;
    ev.respawned = scripts::BeforePhysics(g.map, l.run, l.car, LaneNumbers{run, lane, l}, now, heard, s, ev);
    scripts::GiveInputs(l.car, s.tickMs, in);
    if (l.clips.blocks == nullptr || l.clips.blocks->triggerSurfaceCount == 0u) return;
    // (as MeetMovingTriggers, which would tell Twin's own race)
    s.raceClips.meetsMovingTriggers = model::MeetsTriggers(s.vel) ? 1u : 0u;
    moving::Shape car[8];
    moving::Near near[kNear];
    const Places places{l.run, g.map};
    const CarShapesG &shapes = ShapesIn(g.map, l);
    const int found = FindNear(*l.clips.blocks, shapes, s, race::TwBodyRot(l.race, s), true, car, near, lost, places);
    std::uint32_t triggers[kNear];
    int hits = 0;
    moving::MeetTriggers(*l.clips.blocks, near, found, car, [&](std::uint32_t trigger) {
        if (hits < kNear) triggers[hits++] = trigger;
        else ++*lost;
    });
    for (int i = 0; i < hits; ++i) scripts::MeetTrigger(g.map, l.run, l.car, *l.numbers, triggers[i], s, ev);
}

__device__ bool ScriptSubstep(const ScriptRun &run, std::uint32_t lane, model::TwinState &s, model::CarTickIn &in, float h, bool askFinish,
                              model::RespTick &tick, race::TwRaceEvents &ev, GpuContacts &contacts, std::uint32_t *lost) {
    const scripts::ScriptMap &map = run.map->map;
    ScriptLane &l = LaneOf(run, lane);
    if (l.car.changed != 0u) {
        LaneNumbers{run, lane, l}.Make(map, l.run, l.car);
        scripts::GiveFeedback(l.car, in);
    }
    model::M3 Rw, R;
    MoveCar(run, l, s, in, h, Rw, R, contacts, lost);
    bool all = map.configuration->scripts.handlesContacts != 0u && contacts.n > 0, finishes = false;
    const scripts::CudaSceneActor *const actors = scripts::exact::collision::detail::SceneSection<scripts::CudaSceneActor>(map.scene, map.scene->actors);
    for (int i = 0; i < contacts.n; ++i) {
        if ((contacts.c[i].flags & model::kRespTrigger) == 0u) continue;
        const scripts::CudaSceneActor &actor = actors[map.actorOfTrigger[contacts.c[i].peerId]];
        all = all || scripts::Passes(map, s, actor);
        finishes = finishes || (actor.hasCheckpoint && static_cast<BlockRaceRole>(actor.checkpointRole) != BlockRaceRole::Checkpoint);
    }
    if (all && finishes && askFinish) return false;
    l.car.state.body.current.linearCorrectionSpeed = {};
    model::RespOut out;
    if (all) {
        scripts::RespondToAll(map, l.run, l.car, *l.numbers, Rw, contacts.c, contacts.n, s, ev, tick, out);
        return true;
    }
    Respond(*l.numbers, s, R, Rw, contacts.c, contacts.n, tick, out);
    for (std::uint32_t i = 0u; i < out.triggerCount; ++i) {
        const race::TwTriggerHit hit = HitOf(contacts.c[out.trigger[i]]);
        race::TwRaceOnTriggerHits(l.race, s, &hit, 1u, ev);
    }
    return true;
}

__device__ bool TouchesFinish(const ScriptRun &run, std::uint32_t lane, model::TwinState &s, const model::CarTickIn &in, float h,
                              GpuContacts &contacts, std::uint32_t *lost) {
    ScriptLane &l = LaneOf(run, lane);
    model::M3 Rw, R;
    MoveCar(run, l, s, in, h, Rw, R, contacts, lost);
    race::TwRaceEvents ev{};
    for (int i = 0; i < contacts.n; ++i) {
        if ((contacts.c[i].flags & model::kRespTrigger) == 0u) continue;
        const race::TwTriggerHit hit = HitOf(contacts.c[i]);
        race::TwRaceOnTriggerHits(l.race, s, &hit, 1u, ev);
    }
    return s.raceCompleted != 0u;
}

__device__ void EndScriptTick(const ScriptRun &run, std::uint32_t lane, model::TwinState &s, const model::RespTick &tick, race::TwRaceEvents &ev,
                              bool finishedInStep) {
    const ScriptsG &g = *run.map;
    ScriptLane &l = LaneOf(run, lane);
    l.afterStep = s;
    l.respawnsAfterStep = scripts::AfterPhysics(l.run, l.car, *l.numbers, tick, s);
    scripts::GiveState(l.car, *l.numbers, s);
    auto &c = l.car.state;
    const bool finished = c.race.progress.raceCompleted && l.completed == 0u;
    ev.raceCompleted = finished ? 1u : 0u;
    if (finished && !finishedInStep) race::TwStoreFinish(s, static_cast<std::uint64_t>(s.tickMs) * 1000000u - 1u);   // (ReplayFinishTimeAtTickStart)
    if (g.map.configuration->blockClock != scripts::CudaBlockClock::Still) scripts::exact::race_clips::MoveBlocks(g.map.configuration, c.raceClips, s.tickMs);
    if (l.clips.blocks != nullptr) s.raceClips.blockTicks = model::BlockTicksOf(*l.clips.blocks, c.raceClips.blockClockMs);
}

__device__ void SaveScripts(const ScriptRun &run, std::uint32_t lane) {
#if TW_GPU_SCRIPTS_AT_HAND
    CopyQuads(PlaceOf(run, lane), run.mine, kSavedBytes);
#else
    (void)run;
    (void)lane;
#endif
}
__device__ void LoadScripts(const ScriptRun &run, std::uint32_t lane, const DevPacks &packs) {
#if TW_GPU_SCRIPTS_AT_HAND
    CopyQuads(run.mine, PlaceOf(run, lane), kSavedBytes);
#endif
    Attach(run, lane, packs, LaneOf(run, lane));
}

__device__ ScriptedCar CarOfScripts(const ScriptRun &run, std::uint32_t lane) {
    ScriptLane &l = LaneOf(run, lane);
    const auto &wheels = l.car.state.vehicle.wheels.values;
    static_assert(sizeof l.car.state.body.current.rotation == 9u * sizeof(float) && sizeof wheels[0].restPose == 12u * sizeof(float));
    return {&l.car.state.body.current.rotation, {&wheels[0].restPose, &wheels[1].restPose, &wheels[2].restPose, &wheels[3].restPose}, &l.afterStep, {l.car.scale.x, l.car.scale.y, l.car.scale.z}, l.run.car->car, l.respawnsAfterStep, l.car.state.race.progress.raceGivenUp,
            l.car.failed != 0u || l.run.Failed()};
}

}  // namespace dev

struct ScriptPacks::Dev {
    DevBuffer configuration, scene, cars, actorOfTrigger, firstSurface;
    struct Start {
        DevBuffer car, words, ticks, numbers, map;
    };
    Start starts[2];   // every SetStart's alternately
    int now = 0;
    scripts::ScriptMap map;
    std::size_t laneBytes = 0u;
};

ScriptPacks::ScriptPacks() = default;
ScriptPacks::~ScriptPacks() = default;

bool ScriptPacks::Upload(const HostScripts &host, std::string *error) {
    auto d = std::make_unique<Dev>();
    d->map = *host.map;
    scripts::ScriptMap &map = d->map;
    if (!d->configuration.Put(host.configuration, host.configurationBytes, error) || !d->scene.Put(host.scene, host.sceneBytes, error) ||
        !d->cars.Put(map.cars, sizeof(model::CarForceConsts) * host.carCount, error) ||
        !d->actorOfTrigger.Put(map.actorOfTrigger, sizeof(std::uint32_t) * map.triggerCount, error) ||
        !d->firstSurface.Put(map.firstSurface, sizeof(std::uint32_t) * (host.actorCount + std::size_t{1u}), error))
        return false;
    map.configuration = static_cast<const scripts::CudaPackedStaticConfigurationHeader *>(d->configuration.ptr);
    map.scene = static_cast<const scripts::CudaPackedSceneHeader *>(d->scene.ptr);
    map.cars = static_cast<const model::CarForceConsts *>(d->cars.ptr);
    map.actorOfTrigger = static_cast<const std::uint32_t *>(d->actorOfTrigger.ptr);
    map.firstSurface = static_cast<const std::uint32_t *>(d->firstSurface.ptr);
    d->laneBytes = sizeof(dev::ScriptLane) + dev::kNumbersRoom + (map.places.words * std::size_t{4u} + 63u) / 64u * 64u;
    dev_ = std::move(d);
    return SetStart(host, error);
}

bool ScriptPacks::SetStart(const HostScripts &host, std::string *error) {
    Dev &d = *dev_;
    if (host.wordCount > d.map.places.stack) return *error = "twin gpu: the scripts' state at the start is too long", false;
    if (host.numbers.size() != scripts::kCarNumbersBytes) return *error = "twin gpu: the car's numbers at the scripts' start are missing", false;
    // into the buffers that no batch in flight reads, as SearchEngine::SetStarts
    Dev::Start &to = d.starts[1 - d.now];
    if (!to.car.Put(host.car, sizeof(scripts::CudaCandidatePhysicsState), error) || !to.words.Put(host.words, sizeof(std::uint32_t) * host.wordCount, error) ||
        !to.numbers.Put(host.numbers.data(), host.numbers.size(), error) || !to.ticks.Put(host.ticks, sizeof(scripts::CudaControlTick) * host.tickCount, error))
        return false;
    const ScriptsG g{d.map, static_cast<const scripts::CudaCandidatePhysicsState *>(to.car.ptr), static_cast<const std::uint32_t *>(to.words.ptr),
                     host.wordCount, *host.shapes, static_cast<const scripts::CudaControlTick *>(to.ticks.ptr),
                     static_cast<const model::CarForceConsts *>(to.numbers.ptr)};
    if (!to.map.Put(&g, sizeof g, error) || !Check(cudaStreamSynchronize(nullptr), "scripts H2D", error)) return false;
    d.now = 1 - d.now;
    return true;
}

const ScriptsG *ScriptPacks::Now() const { return static_cast<const ScriptsG *>(dev_->starts[dev_->now].map.ptr); }
std::size_t ScriptPacks::LaneBytes() const { return dev_->laneBytes; }

}  // namespace tw::gpu
