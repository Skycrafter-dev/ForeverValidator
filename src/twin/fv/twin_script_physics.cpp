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

namespace {

// A candidate at one moment, but for its TwinState.
struct Moment {
    std::vector<std::uint32_t> words;
    scripts::Run run;
    scripts::ScriptCar car;
    CarForceConsts k;
};

}  // namespace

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
        clips.scales = &car.scale;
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

    // Without the stack, which is empty between events.
    template <bool kSave>
    void Copy(Moment &moment) {
        const std::uint32_t memory = sim::CudaRaceScriptPlaces::Memory;
        if constexpr (kSave) moment.words.resize(words.size());
        std::vector<std::uint32_t> &from = kSave ? words : moment.words, &to = kSave ? moment.words : words;
        const std::uint32_t used = memory + from[memory + ::forevervalidator::scripts::ScriptMemory::HeapTop];
        std::memcpy(to.data(), from.data(), used * std::size_t{4u});
        std::memcpy(to.data() + map.places.car, from.data() + map.places.car, (words.size() - map.places.car) * 4u);
        if constexpr (kSave) {
            moment.run = run;
            moment.car = car;
            std::memcpy(static_cast<void *>(&moment.k), &k, scripts::kCarNumbersBytes);
        } else {
            run = moment.run;
            car = moment.car;
            std::memcpy(static_cast<void *>(&k), &moment.k, scripts::kCarNumbersBytes);
        }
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
        finish.reset();
        return Works();
    }
    void TakeBlockClock() {
        if (packs.clips.blocks != nullptr)
            s.raceClips.blockTicks = model::BlockTicksOf(*packs.clips.blocks, car.state.raceClips.blockClockMs);
    }
    bool Works() const { return car.failed == 0u && !run.Failed(); }

    bool Step(const ReplayControlTick &tick);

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
    tw::collide::MovingCollision blocks;
    std::unique_ptr<tw::step::CollisionCache> cache;
    tw::step::Events events;
    std::uint32_t respawnsBefore = 0u, respawnsAfter = 0u;
    // Before the car touched the finish in the step that it is in; the end of the tick, while the finish time is worked out.
    std::optional<Moment> finish, end;
    bool finishKept = false;
};

namespace {

// TwinStages for a car with scripts: RunTick takes these in place of its.
struct ScriptStages : tw::step::TwinStages {
    using Impl = ScriptPhysics::Impl;
    Impl &of;
    const sim::CudaControlTick *tick = nullptr;     // null: a step that is run again for the finish time
    const ReplayScriptInputs *inputs = nullptr;
    bool completed = false;                         // before the tick

    explicit ScriptStages(Impl &impl) : TwinStages(impl.step, impl.cache.get()), of(impl) {}

    void TickBegin(TwinState &s, tw::step::TickContext &t) {
        race::TwRaceEventsClear(raceEv);
        std::memset(&respTick, 0, sizeof respTick);
        completed = of.car.state.race.progress.raceCompleted;
        t.respawned = scripts::BeforePhysics(of.map, of.run, of.car, of.k, *tick, *inputs, s, raceEv);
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
    void SubstepBegin(TwinState &, float) {
        if (of.car.changed == 0u) return;
        scripts::MakeCar(of.map, of.run, of.car, of.k);
        TakeShapes();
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
        if (finishes && tick != nullptr && s.raceCompleted == 0u) {
            if (!of.finish) of.finish.emplace();
            of.Copy<true>(*of.finish);
            of.finishKept = true;
        }
        model::M3 before;
        std::memcpy(&before, pose.rot, sizeof before);
        scripts::RespondToAll(of.map, of.run, of.car, of.k, before, c, s, raceEv, respTick, out);
    }
    void TickEnd(TwinState &s, tw::step::TickContext &t, const tw::step::FinishSubstep &finish) {
        const bool byStep = finish.found && of.finishKept;
        if (byStep) RefineFinish(s, t, finish);   // before the scripts see the end of the tick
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
    // R4.2, as TwinStages does it: the step that completes the race again, shorter and shorter.
    void RefineFinish(TwinState &s, const tw::step::TickContext &t, const tw::step::FinishSubstep &finish) {
        if (!of.end) of.end.emplace();
        of.Copy<true>(*of.end);
        tw::step::TickContext probeTick = t;
        const auto probe = [&](float partial) {
            of.Copy<false>(*of.finish);
            TwinState q;
            std::memcpy(&q, &finish.start, sizeof q);
            ScriptStages again(of);
            again.TakeShapes();
            RunSubstep(again, q, probeTick, partial, scratch);
            return q.raceCompleted != 0u;
        };
        const race::TwFinishSubstep sub{s.tickMs, finish.startSeconds, finish.duration};
        std::uint64_t lower = 0u, upper = 0u;
        const bool found = race::TwRefineFinish(sub, probe, &lower, &upper);
        of.Copy<false>(*of.end);
        TakeShapes();
        if (found) race::TwStoreFinish(s, lower);
    }
};

}  // namespace

bool ScriptPhysics::Impl::Step(const ReplayControlTick &tick) {
    math::FpGuard guard;
    const sim::CudaControlTick flat = sim::FlattenCudaControlTick(tick);
    finishKept = false;
    ScriptStages stages(*this);
    stages.tick = &flat;
    stages.inputs = &tick.scriptInputs;
    tw::step::TickContext t;
    RunTick(stages, s, 0u, t);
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
    return Works();
}

ScriptPhysics::ScriptPhysics(const TwinWorldPacks &packs) : impl_(new Impl(packs)) {}
ScriptPhysics::~ScriptPhysics() = default;
bool ScriptPhysics::Begin(const ScriptStart &start) { return impl_->Begin(start); }
bool ScriptPhysics::Step(const ReplayControlTick &tick) { return impl_->Step(tick); }
const TwinState &ScriptPhysics::State() const { return impl_->s; }
const CudaCandidatePhysicsState &ScriptPhysics::Car() const { return impl_->car.state; }
float ScriptPhysics::CarScale() const { return impl_->car.scale; }
std::uint32_t ScriptPhysics::CarModel() const { return impl_->run.car->car; }
const tw::step::Events &ScriptPhysics::Events() const { return impl_->events; }
const TwinState &ScriptPhysics::AfterStep() const { return impl_->afterStep; }
std::uint32_t ScriptPhysics::RespawnsBeforeStep() const { return impl_->respawnsBefore; }
std::uint32_t ScriptPhysics::RespawnsAfterStep() const { return impl_->respawnsAfter; }

}  // namespace tw::fv
