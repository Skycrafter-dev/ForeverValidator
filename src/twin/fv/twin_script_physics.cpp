// Twin on the processor for a map with scripts (twin_script_physics.h).
#include "simulation/backends/cuda/cuda_code_on_processor.h"   // before everything of the cards

#include "twin_script_physics.h"

#include <algorithm>
#include <cstring>
#include <optional>

#include "engine/game/race_script_plan.h"
#include "simulation/backends/cuda/cuda_scene_storage.h"
#include "simulation/backends/cuda/cuda_timeline_executor.h"
#include "simulation/control/replay_control_timeline.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "../gpu/tw_gpu.h"
#include "../gpu/tw_gpu_session.h"
#include "host_car.h"
#include "tw_collision_choice.h"
#include "tw_fpenv.h"
#include "tw_sized_collision.h"
#include "twin_script_car.cuh"
#include "twin_stages.h"
#include "twin_world_packs.h"

namespace tw::fv {

namespace sim = forevervalidator::simulation;
namespace moving = tw::collide::moving;
using sim::CudaCandidatePhysicsState;
using tw::model::CarForceConsts;
using tw::model::TwinState;

struct ScriptWorld {
    std::vector<std::byte> configuration, scene;
    std::vector<CarForceConsts> cars;
    std::vector<std::uint32_t> actorOfTrigger, firstSurface;
    scripts::ScriptMap map;   // over these
    tw::collision_choice::Choice collision;
};

std::shared_ptr<const ScriptWorld> CompileScriptWorld(const sim::CudaHostScene &scene, const sim::CudaHostStaticConfiguration &config,
                                                      const TwinWorldPacks &packs, std::string *diag) {
    const auto refuse = [&](const std::string &why) {
        if (diag) *diag = "twin scripts: " + why;
        return nullptr;
    };
    auto world = std::make_shared<ScriptWorld>();
    if (!sim::PackCudaStaticConfiguration(config, &world->configuration) || !sim::PackCudaScene(scene, &world->scene))
        return refuse("the map could not be packed");
    scripts::ScriptMap &map = world->map;
    map.configuration = reinterpret_cast<const sim::CudaPackedStaticConfigurationHeader *>(world->configuration.data());
    map.scene = reinterpret_cast<const sim::CudaPackedSceneHeader *>(world->scene.data());
    std::string why;
    world->cars.resize(config.carSetups.size());
    for (std::size_t setup = 0; setup < world->cars.size(); ++setup)
        if (!CompileCarForceConsts(config, &world->cars[setup], &why, setup)) return refuse(why);
    if (world->cars.empty()) return refuse("no car");
    map.cars = world->cars.data();
    map.triggerCount = packs.race.triggerCount;
    map.requiredCps = packs.race.requiredCps;
    world->actorOfTrigger.assign(map.triggerCount, 0u);
    for (std::size_t actor = 0; actor < packs.view.actors.size(); ++actor) {
        const std::uint16_t trigger = packs.view.actors[actor].trigger;
        if (trigger != tw::world::kNoTrigger) world->actorOfTrigger[trigger] = static_cast<std::uint32_t>(actor);
    }
    map.actorOfTrigger = world->actorOfTrigger.data();
    // (the surfaces come actor by actor)
    world->firstSurface.assign(scene.actors.size() + 1u, 0u);
    std::uint32_t last = 0u;
    for (const sim::CudaSceneSurface &surface : scene.surfaces) {
        if (surface.actorIndex < last || surface.actorIndex >= scene.actors.size()) return refuse("the surfaces are not in the actors' order");
        last = surface.actorIndex;
        ++world->firstSurface[surface.actorIndex + 1u];
    }
    for (std::size_t actor = 0; actor < scene.actors.size(); ++actor) world->firstSurface[actor + 1u] += world->firstSurface[actor];
    map.firstSurface = world->firstSurface.data();
    for (std::size_t actor = 0; actor < scene.actors.size(); ++actor)
        if (scene.actors[actor].installationOrder != actor) return refuse("the actors are not in the order they were installed");
    const sim::CudaPackedRaceScripts &packed = map.configuration->scripts;
    map.places = sim::PlaceCudaRaceScripts(packed, packed.memoryWords, false);
    map.changesShapes = packed.shapeCount != 0u || packs.clips.shapes != nullptr ? 1u : 0u;
    if (!tw::collision_choice::Resolve(packs.collisionName, tw::collide::CollideOptions{}, &world->collision)) return refuse("collision stage");
    return world;
}

bool ImportScriptStart(const ReplaySimulationInstanceClone &clone, ScriptStart *out, std::string *diag) {
    const auto state = std::make_unique<sim::CudaCandidateState>();
    if (sim::EncodeCudaCandidateState(clone, 0u, 0u, 0u, 1u, state.get()) != sim::CudaStateConversionResult::Success) {
        if (diag) *diag = "twin scripts: the state could not be taken";
        return false;
    }
    out->car = *state;
    const auto &scripts = clone.runtime.vehicle.scripts;
    out->words = sim::PackCudaCandidateScripts({scripts.memory, scripts.respawnCount, scripts.stopped});
    return true;
}

void AddScriptInput(std::uint32_t action, bool active, std::int32_t analog, ReplayScriptInputs *inputs) {
    sim::cuda::race_scripts::AddInput(*inputs, action, active, analog);
}

// The car's numbers where the search starts (ScriptPhysics::Impl::Begin).
static std::vector<unsigned char> NumbersAtStart(const TwinWorldPacks &packs, const ScriptStart &start) {
    math::FpGuard guard;
    const scripts::ScriptMap &map = packs.scripts->map;
    auto car = std::make_unique<scripts::ScriptCar>();
    auto k = std::make_unique<CarForceConsts>(packs.scripts->cars[0]);
    std::vector<std::uint32_t> words(map.places.words);
    car->state = start.car;
    car->takenSetup = scripts::kNothing;
    car->shapes = packs.shapes;
    if (start.words.size() <= map.places.stack) {   // (else the search refuses the start)
        std::copy(start.words.begin(), start.words.end(), words.begin());
        scripts::Run run = sim::cuda::race_scripts::Open(car->state, map.configuration, map.scene, map.places, words.data());
        sim::cuda::race_scripts::Restore(run);
        scripts::MakeCar(map, run, *car, *k);
    }
    const unsigned char *const bytes = reinterpret_cast<const unsigned char *>(k.get());
    return {bytes, bytes + scripts::kCarNumbersBytes};
}

void ShareScripts(const TwinWorldPacks &packs, const ScriptStart &start, const ReplayControlTick *timeline, std::size_t count,
                  std::vector<sim::CudaControlTick> *ticks, tw::gpu::HostScripts *out) {
    const ScriptWorld &world = *packs.scripts;
    ticks->resize(count);
    for (std::size_t t = 0; t < count; ++t) (*ticks)[t] = sim::FlattenCudaControlTick(timeline[t]);
    out->configuration = world.configuration.data();
    out->configurationBytes = world.configuration.size();
    out->scene = world.scene.data();
    out->sceneBytes = world.scene.size();
    out->map = &world.map;
    out->carCount = static_cast<std::uint32_t>(world.cars.size());
    out->actorCount = static_cast<std::uint32_t>(world.firstSurface.size() - 1u);
    out->car = &start.car;
    out->shapes = &packs.shapes;
    out->words = start.words.data();
    out->wordCount = static_cast<std::uint32_t>(start.words.size());
    out->ticks = ticks->data();
    out->tickCount = static_cast<std::uint32_t>(count);
    out->numbers = NumbersAtStart(packs, start);
}

void ShareScriptInputs(const ReplayScriptInputs &heard, std::vector<std::uint32_t> *at, std::vector<tw::gpu::ScriptInput> *inputs) {
    static_assert(ReplayScriptInputs::Capacity < 16u, "ScriptRun::inputsAt");
    at->push_back(static_cast<std::uint32_t>(inputs->size()) * 16u + heard.count);
    for (std::uint32_t i = 0u; i < heard.count; ++i)
        inputs->push_back({static_cast<std::uint32_t>(heard.inputs[i].kind), heard.inputs[i].value});
}

struct ScriptPhysics::Impl final : tw::collide::BlockPlaces {
    explicit Impl(const TwinWorldPacks &p) : packs(p), world(*p.scripts), map(p.scripts->map) {
        words.resize(map.places.words);
        race = packs.race;
        race.spawns = &car.place;   // TwinState::placedRot
        race.spawnCount = 1u;
        clips = packs.clips;
        clips.cars = &k;
        clips.carCount = 1u;
        clips.models = nullptr;
        clips.shapes = map.changesShapes != 0u ? &car.shapes : nullptr;
        clips.scales = nullptr;   // (CarScale)
        clips.magnets = 0u;
        step.car = &k;
        step.clips = &clips;
        step.water = packs.Water();
        step.race = &race;
        step.policy = tw::step::PolicyConfig::Fv();   // a speculative step would run scripts that then never ran
        k = world.cars[0];
        if (map.changesShapes == 0u) UseCollision(packs.StillStage());
    }

    void UseCollision(const tw::step::CollisionStage *still) {
        if (packs.clips.blocks != nullptr) {
            blocks.Init(*still, packs.collision, clips);
            blocks.Follow(map.configuration->scripts.changesBlocks != 0u ? this : nullptr);
            step.collision = &blocks;
        } else {
            step.collision = still;
        }
        if (cache == nullptr) cache = step.collision->NewCache();
        else cache->Flush();
    }
    // The car may have got another size.
    bool TakeShapes() {
        if (map.changesShapes == 0u || (sized && std::memcmp(&shapesInUse, &car.shapes, sizeof shapesInUse) == 0)) return true;
        auto stage = std::make_unique<tw::collision_choice::SizedCollision>();
        std::string why;
        if (!stage->Init(packs.view, clips, world.collision, packs.collision, packs.collisionC, &why)) return false;
        shapesInUse = car.shapes;
        usualShapes = std::memcmp(&shapesInUse, &packs.shapes, sizeof shapesInUse) == 0;
        sized = std::move(stage);
        UseCollision(sized.get());
        return true;
    }

    moving::BlockNow Find(std::uint32_t peerId, bool trigger, GmIso4 *location) const override {
        scripts::Run::BlockPlace place;
        if (!run.FindBlock(trigger ? map.actorOfTrigger[peerId] : peerId - 1u, place)) return moving::BlockNow::AsMade;
        if (!place.collides) return moving::BlockNow::Gone;
        if (!place.moved) return moving::BlockNow::AsMade;
        *location = place.location;
        return moving::BlockNow::Placed;
    }

    bool Begin(const ScriptStart &start) {
        math::FpGuard guard;
        car = scripts::ScriptCar{};
        car.state = start.car;
        car.takenSetup = scripts::kNothing;
        car.shapes = packs.shapes;
        if (start.words.size() > map.places.stack) return false;
        std::copy(start.words.begin(), start.words.end(), words.begin());
        run = sim::cuda::race_scripts::Open(car.state, map.configuration, map.scene, map.places, words.data());
        sim::cuda::race_scripts::Restore(run);
        scripts::MakeCar(map, run, car, k);
        s = TwinState{};
        scripts::GiveState(car, k, s);
        s.tickMs = car.state.world.tickTimeMs;
        s.raceClips.raceStarted = car.state.raceClips.raceStarted;
        s.acceptedEvents = static_cast<std::uint16_t>(car.state.race.progress.totalCheckpointEventCount);
        TakeBlockClock();
        return Works();
    }
    void TakeBlockClock() {
        if (packs.clips.blocks != nullptr)
            s.raceClips.blockTicks = model::BlockTicksOf(*packs.clips.blocks, car.state.raceClips.blockClockMs);
    }
    bool Works() const { return car.failed == 0u && !run.Failed(); }

    // One tick alone; or its two ends, around what the lanes make of it (batch/host_cars.h).
    bool Step(const ReplayControlTick &tick);
    void TakeEvents(const tw::step::TickContext &t);
    struct Tick;
    std::shared_ptr<Tick> together;

    const TwinWorldPacks &packs;
    const ScriptWorld &world;
    const scripts::ScriptMap &map;
    std::vector<std::uint32_t> words;
    scripts::Run run;
    scripts::ScriptCar car{};
    CarForceConsts k;
    TwinState s{}, afterStep{};
    tw::race::TwRaceMap race;
    tw::model::TwinRaceClips clips;
    tw::step::TwinPacks step;
    std::unique_ptr<tw::collision_choice::SizedCollision> sized;
    tw::collide::CarShapes shapesInUse{};
    bool usualShapes = false;   // they are the world's
    tw::collide::MovingCollision blocks;
    std::unique_ptr<tw::step::CollisionCache> cache;
    tw::step::Events events;
    std::uint32_t respawnsBefore = 0u, respawnsAfter = 0u;
};

namespace {

// A step that only asks whether the car touches the finish in it: the scripts do not hear of it.
struct TouchStages : tw::step::TwinStages {
    using TwinStages::TwinStages;
    GmVec3 shift{};   // scripts::Shift
    void Integrate(TwinState &s, const model::CarForceOut &f, float h) {
        TwinStages::Integrate(s, f, h);
        scripts::Shift(shift, h, s);
    }
    void Respond(TwinState &s, const tw::step::SubstepPose &, const tw::step::SubstepContacts &c, model::RespOut &out) {
        out = {};
        for (int i = 0; i < c.n; ++i) {
            if ((c.c[i].flags & model::kRespTrigger) == 0u) continue;
            const race::TwTriggerHit hit{static_cast<std::uint16_t>(c.c[i].peerId), c.c[i].shape, 0u};
            race::TwRaceOnTriggerHits(*p.race, s, &hit, 1u, raceEv);
        }
    }
};

// TwinStages for a car with scripts: RunTick takes these in place of its.
struct ScriptStages : tw::step::TwinStages {
    using Impl = ScriptPhysics::Impl;
    Impl &of;
    const sim::CudaControlTick *tick = nullptr;
    const ReplayScriptInputs *inputs = nullptr;
    bool completed = false;                         // before the tick
    tw::step::TickContext *now = nullptr;
    TwinState start;                                // of the step
    GmVec3 shift{};                                 // in the step
    float duration = 0.0f;
    double elapsed = 0.0;                           // seconds of the tick before it
    std::uint64_t finishLowerNs = 0u;
    bool finishFound = false;

    explicit ScriptStages(Impl &impl) : TwinStages(impl.step, impl.cache.get()), of(impl) {}

    void TickBegin(TwinState &s, tw::step::TickContext &t) {
        race::TwRaceEventsClear(raceEv);
        std::memset(&respTick, 0, sizeof respTick);
        completed = of.car.state.race.progress.raceCompleted;
        now = &t;
        t.respawned = scripts::BeforePhysics(of.map, of.run, of.car, scripts::OwnNumbers{of.k}, *tick, *inputs, s, raceEv);
        TakeShapes();
        scripts::GiveInputs(of.car, s.tickMs, t.in);
        if (tw::step::MeetsMovingTriggers(p)) {
            s.raceClips.meetsMovingTriggers = model::MeetsTriggers(s.vel) ? 1u : 0u;
            std::vector<std::uint32_t> triggers;
            p.collision->MeetMovingTriggers(s, race::TwBodyRot(*p.race, s), &triggers);
            for (const std::uint32_t trigger : triggers) scripts::MeetTrigger(of.map, of.run, of.car, of.k, trigger, s, raceEv);
            t.triggerHits += static_cast<std::uint32_t>(triggers.size());
        }
    }
    void TakeShapes() {
        if (!of.TakeShapes()) of.car.failed = 1u;
    }
    void SubstepBegin(TwinState &s, float h) {
        elapsed += static_cast<double>(duration);
        duration = h;
        if (s.raceCompleted == 0u) std::memcpy(&start, &s, sizeof start);
        if (of.car.changed != 0u) Remake();
    }
    void Remake() {
        scripts::OwnNumbers{of.k}.Make(of.map, of.run, of.car);
        scripts::GiveFeedback(of.car, now->in);
        TakeShapes();
    }
    void Integrate(TwinState &s, const model::CarForceOut &f, float h) {
        TwinStages::Integrate(s, f, h);
        GmVec3 &speed = of.car.state.body.current.linearCorrectionSpeed;
        shift = speed;
        speed = {};
        scripts::Shift(shift, h, s);
    }
    void Respond(TwinState &s, const tw::step::SubstepPose &pose, const tw::step::SubstepContacts &c, model::RespOut &out) {
        bool all = of.map.configuration->scripts.handlesContacts != 0u && c.n > 0, finishes = false;
        const sim::CudaSceneActor *const actors =
                sim::cuda::collision::detail::SceneSection<sim::CudaSceneActor>(of.map.scene, of.map.scene->actors);
        for (int i = 0; i < c.n; ++i) {
            if ((c.c[i].flags & model::kRespTrigger) == 0u) continue;
            const sim::CudaSceneActor &actor = actors[of.map.actorOfTrigger[c.c[i].peerId]];
            all = all || scripts::Passes(of.map, s, actor);
            finishes = finishes || (actor.hasCheckpoint && static_cast<BlockRaceRole>(actor.checkpointRole) != BlockRaceRole::Checkpoint);
        }
        if (!all) return TwinStages::Respond(s, pose, c, out);
        if (finishes && s.raceCompleted == 0u) RefineFinish(s.tickMs);
        model::M3 before;
        std::memcpy(&before, pose.rot, sizeof before);
        scripts::RespondToAll(of.map, of.run, of.car, of.k, before, c.c, c.n, s, raceEv, respTick, out);
    }
    void TickEnd(TwinState &s, tw::step::TickContext &t, const tw::step::FinishSubstep &finish) {
        const bool byStep = finish.found;
        if (byStep && finishFound) race::TwStoreFinish(s, finishLowerNs);
        of.afterStep = s;
        of.respawnsAfter = scripts::AfterPhysics(of.run, of.car, of.k, respTick, s);
        scripts::GiveState(of.car, of.k, s);
        auto &c = of.car.state;
        t.finished = c.race.progress.raceCompleted && !completed;
        if (t.finished) t.finishTickMs = s.tickMs;
        if (t.finished && !byStep) race::TwStoreFinish(s, static_cast<std::uint64_t>(s.tickMs) * 1000000u - 1u);   // (ReplayFinishTimeAtTickStart)
        const auto *const first = of.map.configuration;
        if (first->blockClock != sim::CudaBlockClock::Still) sim::cuda::race_clips::MoveBlocks(first, c.raceClips, s.tickMs);
        of.TakeBlockClock();
        t.respawned += of.respawnsAfter;
        t.checkpoints = raceEv.cpAccepted;
        t.cpLastSlot = raceEv.cpLastSlot;
        t.wheelContacts = respTick.wheelContacts;
        t.bodyContacts = respTick.bodyContacts;
        for (int axis = 0; axis < 3; ++axis) t.bodyNormalSum[axis] = respTick.bodyNormalSum[axis];
        t.finishPassage = raceEv.finish != 0u;
    }
    // R4.2: the step in which the car touches the finish, shorter and shorter, before any script hears of it.
    void RefineFinish(std::uint32_t tickMs) {
        tw::step::TickContext probeTick = *now;
        const auto probe = [&](float partial) {
            TwinState q;
            std::memcpy(&q, &start, sizeof q);
            TouchStages touch(of.step, of.cache.get());
            touch.shift = shift;
            RunSubstep(touch, q, probeTick, partial, scratch);
            return q.raceCompleted != 0u;
        };
        std::uint64_t upper = 0u;
        finishFound = race::TwRefineFinish({tickMs, elapsed, duration}, probe, &finishLowerNs, &upper);
    }
};

}  // namespace

// A tick of this car beside others: ScriptStages' steps, called from the lanes.
struct ScriptPhysics::Impl::Tick final : tw::step::HostCar {
    Impl &of;
    std::optional<ScriptStages> stages;
    tw::step::TickContext now;
    sim::CudaControlTick flat;
    const ReplayControlTick *given = nullptr;

    explicit Tick(Impl &impl) : of(impl) {
        state = &of.s;
        car = &of.k;
        water = of.step.water;
        changed = &of.car.changed;
        push = &of.car.state.body.current.linearCorrectionSpeed.x;
        tick = &now;
        ownDetect = of.map.changesShapes != 0u || of.packs.clips.blocks != nullptr;
        respondsAlone = of.map.configuration->scripts.handlesContacts != 0u;
    }
    void Begin() override {
        flat = sim::FlattenCudaControlTick(*given);
        stages.emplace(of);
        stages->tick = &flat;
        stages->inputs = &given->scriptInputs;
        now = tw::step::TickContext{};
        stages->TickBegin(of.s, now);
        now.plan = stages->Plan(of.s, now);
    }
    void Change() override { stages->Remake(); }
    void Move(float h, model::CarForceOut &out, model::M3 &post) override {
        stages->Forces(of.s, now, h, out);
        stages->TwinStages::Integrate(of.s, out, h);
        post = stages->Rpost;
    }
    void Detect(tw::step::SubstepContacts &out) override { stages->Detect(of.s, out); }
    bool DetectsAlone() override {
        return (of.map.changesShapes != 0u && !of.usualShapes) || (of.packs.clips.blocks != nullptr && of.blocks.LooksItself(of.s));
    }
    bool Accepts(const tw::step::SubstepContacts &found) override { return of.packs.clips.blocks == nullptr || !of.blocks.LooksAgain(found); }
    void Respond(const model::CarForceOut &f, const model::M3 &post, const tw::step::SubstepContacts &contacts, const TwinState &start,
                 double elapsed, float h, model::RespTick &counts) override {
        stages->start = start;
        stages->elapsed = elapsed;
        stages->duration = h;
        stages->shift = {pushed[0], pushed[1], pushed[2]};
        stages->Rpost = post;
        stages->respTick = counts;
        tw::step::SubstepPose pose;
        std::memcpy(pose.pos, f.posePos, sizeof pose.pos);
        std::memcpy(pose.rot, f.poseRot, sizeof pose.rot);
        model::RespOut out;
        stages->Respond(of.s, pose, contacts, out);
        if (out.triggerCount != 0u) stages->RaceHits(of.s, contacts, out, now);
        counts = stages->respTick;
    }
    void End(const model::RespTick &counts, bool finished) override {
        stages->respTick = counts;
        tw::step::FinishSubstep finish;
        finish.found = finished;
        stages->TickEnd(of.s, now, finish);
        of.TakeEvents(now);
    }
};

void ScriptPhysics::StepTogether(const tw::isa::TickTable &table, void *lanes, ScriptPhysics *const *cars, const ReplayControlTick *const *ticks,
                                 int count, bool *works) {
    math::FpGuard guard;
    tw::step::HostCar *list[16];
    for (int l = 0; l < count; ++l) {
        list[l] = nullptr;
        if (cars[l] == nullptr) continue;
        Impl &car = *cars[l]->impl_;
        if (!car.together) car.together = std::make_shared<Impl::Tick>(car);
        car.together->given = ticks[l];
        list[l] = car.together.get();
    }
    table.tickHostCars(lanes, count, list);
    for (int l = 0; l < count; ++l) works[l] = cars[l] != nullptr && cars[l]->impl_->Works();
}

bool ScriptPhysics::Impl::Step(const ReplayControlTick &tick) {
    math::FpGuard guard;
    const sim::CudaControlTick flat = sim::FlattenCudaControlTick(tick);
    ScriptStages stages(*this);
    stages.tick = &flat;
    stages.inputs = &tick.scriptInputs;
    tw::step::TickContext t;
    RunTick(stages, s, 0u, t);
    TakeEvents(t);
    return Works();
}

void ScriptPhysics::Impl::TakeEvents(const tw::step::TickContext &t) {
    respawnsBefore = t.respawned - respawnsAfter;
    events = {};
    events.ticks = 1u;
    events.substeps = t.substepsRun;
    events.respawns = t.respawned;
    events.checkpoints = t.checkpoints;
    events.cpLastSlot = t.cpLastSlot;
    events.finishPassage = t.finishPassage;
    events.wheelContacts = t.wheelContacts;
    events.bodyContacts = t.bodyContacts;
    for (int axis = 0; axis < 3; ++axis) events.bodyNormalSum[axis] = t.bodyNormalSum[axis];
    events.finished = t.finished;
    events.finishTickMs = t.finishTickMs;
    if (t.finished && s.finishPresent) events.finishLowerNs = (static_cast<std::uint64_t>(s.finishLowerNs[1]) << 32) | s.finishLowerNs[0];
}

struct ScriptPhysics::Place {
    std::vector<std::uint32_t> memory, own;   // ScriptPhysics::Impl::words but the stack, which is empty between ticks
    scripts::Run run;
    scripts::ScriptCar car;
    CarForceConsts k;
    TwinState s;
};
std::shared_ptr<const ScriptPhysics::Place> ScriptPhysics::Save() const {
    auto place = std::make_shared<Place>();
    // (as much of the memory as the scripts use: RaceScriptRun::Keep)
    constexpr std::uint32_t memory = sim::CudaRaceScriptPlaces::Memory;
    const std::uint32_t used = memory + impl_->words[memory + forevervalidator::scripts::ScriptMemory::HeapTop];
    place->memory.assign(impl_->words.begin(), impl_->words.begin() + std::min(used, impl_->map.places.stack));
    place->own.assign(impl_->words.begin() + impl_->map.places.car, impl_->words.end());
    place->run = impl_->run;
    place->car = impl_->car;
    place->k = impl_->k;
    place->s = impl_->s;
    return place;
}
void ScriptPhysics::Resume(const Place &place) {
    std::copy(place.memory.begin(), place.memory.end(), impl_->words.begin());
    std::copy(place.own.begin(), place.own.end(), impl_->words.begin() + impl_->map.places.car);
    impl_->car = place.car;
    // The run points into its own words, and so do some sections of the car's configuration there, which are counted from it.
    scripts::Run &run = impl_->run;
    run = sim::cuda::race_scripts::Open(impl_->car.state, impl_->map.configuration, impl_->map.scene, impl_->map.places, impl_->words.data());
    run.setup = place.run.setup;
    run.written = place.run.written;
    run.materialsWritten = place.run.materialsWritten;
    run.unsupported = place.run.unsupported;
    run.timeMs = place.run.timeMs;
    run.controls = place.run.controls;
    run.ownRespawns = place.run.ownRespawns;
    run.contactSurface = place.run.contactSurface;
    if (run.car == place.run.car) return Take(place);
    const std::uint64_t before = reinterpret_cast<std::uint64_t>(place.run.car), now = reinterpret_cast<std::uint64_t>(run.car);
    const std::uint64_t first = reinterpret_cast<std::uint64_t>(place.run.state), size = impl_->words.size() * sizeof(std::uint32_t);
    for (sim::CudaStaticConfigurationSection *section :
         {&run.car->curveKeys, &run.car->transmissionValues, &run.car->collisionShapes, &run.car->materials, &run.car->materialIndexByNaturalId,
          &run.car->fakeContactTextureRgb, &run.car->forceFields, &run.car->waterOccupancy, &run.car->waterPlaneIndices, &run.car->waterPlanes,
          &run.car->ticksWithoutFrame})
        if (before + section->offset - first >= size) section->offset += before - now;   // (the map's own)
    Take(place);
}
void ScriptPhysics::Take(const Place &place) {
    impl_->k = place.k;
    impl_->s = place.s;
}

ScriptPhysics::ScriptPhysics(const TwinWorldPacks &packs) : impl_(new Impl(packs)) {}
ScriptPhysics::~ScriptPhysics() = default;
bool ScriptPhysics::Begin(const ScriptStart &start) { return impl_->Begin(start); }
bool ScriptPhysics::Step(const ReplayControlTick &tick) { return impl_->Step(tick); }
const TwinState &ScriptPhysics::State() const { return impl_->s; }
const CudaCandidatePhysicsState &ScriptPhysics::Car() const { return impl_->car.state; }
GmVec3 ScriptPhysics::CarScale() const { return impl_->car.scale; }
std::uint32_t ScriptPhysics::CarModel() const { return impl_->run.car->car; }
const tw::step::Events &ScriptPhysics::Events() const { return impl_->events; }
const TwinState &ScriptPhysics::AfterStep() const { return impl_->afterStep; }
std::uint32_t ScriptPhysics::RespawnsBeforeStep() const { return impl_->respawnsBefore; }
std::uint32_t ScriptPhysics::RespawnsAfterStep() const { return impl_->respawnsAfter; }
std::vector<std::uint32_t> ScriptPhysics::ScriptMemory() const { return sim::UnpackCudaCandidateScripts(impl_->words).memory; }

}  // namespace tw::fv
