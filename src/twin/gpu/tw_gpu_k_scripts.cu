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
};

namespace dev {
namespace {

// A lane's car. The scripts' words follow it.
struct alignas(64) ScriptLane {
    scripts::Run run;
    scripts::ScriptCar car;
    race::TwRaceMap race;            // of the car's own: TwinState::placedRot
    model::TwinRaceClips clips;
    CarShapesG shapes;
    DevPacks packs;
    model::TwinState afterStep;
    std::uint32_t respawnsAfterStep;
    std::uint32_t completed;         // the race, as the tick began
    alignas(16) unsigned char numbers[(scripts::kCarNumbersBytes + 15u) / 16u * 16u];   // CarForceConsts but for its last member

    __device__ model::CarForceConsts &Car() { return *reinterpret_cast<model::CarForceConsts *>(numbers); }
    __device__ std::uint32_t *Words() { return reinterpret_cast<std::uint32_t *>(this + 1); }
};

__device__ __forceinline__ ScriptLane &LaneOf(const ScriptRun &run, std::uint32_t lane) {
    return *reinterpret_cast<ScriptLane *>(run.lanes + static_cast<std::size_t>(lane) * run.laneBytes);
}

// The car's numbers as the scripts have left them.
__device__ __noinline__ void MakeNumbers(const scripts::ScriptMap &map, ScriptLane &l) {
    scripts::MakeCar(map, l.run, l.car, l.Car());
    if (map.changesShapes != 0u) ShapesOf(l.car.shapes, l.shapes);
}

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
    const DevWorld &w = l.packs.w;
    const CarShapesG &shapes = l.packs.shapes != nullptr ? *l.packs.shapes : w.car;
    const bool placed = l.clips.blocks != nullptr && map.configuration->scripts.changesBlocks != 0u;
    if (placed) {
        if (DetectPlaced(w, map, l, shapes, s, R, false, out)) return;
    } else if (l.clips.blocks != nullptr && DetectMoving(w, *l.clips.blocks, shapes, s, R, out)) {
        return;
    }
    if (l.packs.shapes != nullptr) DetectSized(w, shapes, s.pos, R, s.absorb, out);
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
    ForcesIntegrateOf(l.Car(), map.cars[l.run.setup].fakeTextureRed, l.packs.water, l.race, s, in, h, f);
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
    l.race.spawns = &l.car.place;
    l.race.spawnCount = 1u;
    l.clips = *packs.clips;
    l.clips.cars = &l.Car();
    l.clips.carCount = 1u;
    l.clips.models = nullptr;
    l.clips.shapes = nullptr;   // (packs.shapes)
    l.clips.scales = nullptr;   // (ScriptedCar::scale)
    l.clips.magnets = 0u;
    l.packs = packs;
    l.packs.k = &l.Car();
    l.packs.race = &l.race;
    l.packs.clips = &l.clips;
    l.packs.shapes = map.changesShapes != 0u ? &l.shapes : nullptr;
    std::uint32_t *const words = l.Words();
    for (std::uint32_t i = 0u; i < g.startWordCount; ++i) words[i] = g.startWords[i];
    l.run = scripts::exact::race_scripts::Open(l.car.state, map.configuration, map.scene, map.places, words);
    scripts::exact::race_scripts::Restore(l.run);
    MakeNumbers(map, l);
    s = model::TwinState{};
    scripts::GiveState(l.car, l.Car(), s);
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
    ev.respawned = scripts::BeforePhysics(g.map, l.run, l.car, l.Car(), now, heard, s, ev);
    if (g.map.changesShapes != 0u) ShapesOf(l.car.shapes, l.shapes);
    scripts::GiveInputs(l.car, s.tickMs, in);
    if (l.clips.blocks == nullptr || l.clips.blocks->triggerSurfaceCount == 0u) return;
    // (as MeetMovingTriggers, which would tell Twin's own race)
    s.raceClips.meetsMovingTriggers = model::MeetsTriggers(s.vel) ? 1u : 0u;
    moving::Shape car[8];
    moving::Near near[kNear];
    const Places places{l.run, g.map};
    const CarShapesG &shapes = l.packs.shapes != nullptr ? *l.packs.shapes : l.packs.w.car;
    const int found = FindNear(*l.clips.blocks, shapes, s, race::TwBodyRot(l.race, s), true, car, near, lost, places);
    std::uint32_t triggers[kNear];
    int hits = 0;
    moving::MeetTriggers(*l.clips.blocks, near, found, car, [&](std::uint32_t trigger) {
        if (hits < kNear) triggers[hits++] = trigger;
        else ++*lost;
    });
    for (int i = 0; i < hits; ++i) scripts::MeetTrigger(g.map, l.run, l.car, l.Car(), triggers[i], s, ev);
}

__device__ bool ScriptSubstep(const ScriptRun &run, std::uint32_t lane, model::TwinState &s, model::CarTickIn &in, float h, bool askFinish,
                              model::RespTick &tick, race::TwRaceEvents &ev, GpuContacts &contacts, std::uint32_t *lost) {
    const scripts::ScriptMap &map = run.map->map;
    ScriptLane &l = LaneOf(run, lane);
    if (l.car.changed != 0u) {
        MakeNumbers(map, l);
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
        scripts::RespondToAll(map, l.run, l.car, l.Car(), Rw, contacts.c, contacts.n, s, ev, tick, out);
        return true;
    }
    Respond(l.Car(), s, R, Rw, contacts.c, contacts.n, tick, out);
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
    l.respawnsAfterStep = scripts::AfterPhysics(l.run, l.car, l.Car(), tick, s);
    scripts::GiveState(l.car, l.Car(), s);
    auto &c = l.car.state;
    const bool finished = c.race.progress.raceCompleted && l.completed == 0u;
    ev.raceCompleted = finished ? 1u : 0u;
    if (finished && !finishedInStep) race::TwStoreFinish(s, static_cast<std::uint64_t>(s.tickMs) * 1000000u - 1u);   // (ReplayFinishTimeAtTickStart)
    if (g.map.configuration->blockClock != scripts::CudaBlockClock::Still) scripts::exact::race_clips::MoveBlocks(g.map.configuration, c.raceClips, s.tickMs);
    if (l.clips.blocks != nullptr) s.raceClips.blockTicks = model::BlockTicksOf(*l.clips.blocks, c.raceClips.blockClockMs);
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
        DevBuffer car, words, ticks, map;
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
    d->laneBytes = sizeof(dev::ScriptLane) + (map.places.words * std::size_t{4u} + 63u) / 64u * 64u;
    dev_ = std::move(d);
    return SetStart(host, error);
}

bool ScriptPacks::SetStart(const HostScripts &host, std::string *error) {
    Dev &d = *dev_;
    if (host.wordCount > d.map.places.stack) return *error = "twin gpu: the scripts' state at the start is too long", false;
    // into the buffers that no batch in flight reads, as SearchEngine::SetStarts
    Dev::Start &to = d.starts[1 - d.now];
    if (!to.car.Put(host.car, sizeof(scripts::CudaCandidatePhysicsState), error) || !to.words.Put(host.words, sizeof(std::uint32_t) * host.wordCount, error) ||
        !to.ticks.Put(host.ticks, sizeof(scripts::CudaControlTick) * host.tickCount, error))
        return false;
    const ScriptsG g{d.map, static_cast<const scripts::CudaCandidatePhysicsState *>(to.car.ptr), static_cast<const std::uint32_t *>(to.words.ptr),
                     host.wordCount, *host.shapes, static_cast<const scripts::CudaControlTick *>(to.ticks.ptr)};
    if (!to.map.Put(&g, sizeof g, error) || !Check(cudaStreamSynchronize(nullptr), "scripts H2D", error)) return false;
    d.now = 1 - d.now;
    return true;
}

const ScriptsG *ScriptPacks::Now() const { return static_cast<const ScriptsG *>(dev_->starts[dev_->now].map.ptr); }
std::size_t ScriptPacks::LaneBytes() const { return dev_->laneBytes; }

}  // namespace tw::gpu
