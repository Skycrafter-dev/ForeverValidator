// Twin FV adapter: TwinWorld from an FV session (twin_world_build.h).
#include "twin_world_build.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <new>

#include "compile_car.h"
#include "compile_car_shapes.h"
#include "compile_world.h"
#include "engine/scene/static_scene_model.h"
#include "simulation/backends/cuda/cuda_scene_layout.h"
#include "simulation/backends/cuda/cuda_static_configuration.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "import.h"
#include "twin_api_internal.h"
#include "twin_script_physics.h"
#include "tw_collision_choice.h"
#include "validation/api/physics_sandbox_twin_test_access.h"

namespace tw::fv {

namespace twin = forevervalidator::experimental::twin;
namespace sim = forevervalidator::simulation;

namespace {
double MsSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

bool TwinWorldSourceFromSession(const ReplaySimulationSession &session, const ReplaySimulationDefinition &definition,
                                const ReplaySimulationInstanceClone &clone, TwinWorldSource *src, std::string *diag) {
    TwinWorldSource s;
    s.models = &session.StaticModels();
    s.definition = &definition;
    if (!session.StartSpawnLocation(definition.startLine, s.startSpawn)) {
        if (diag) *diag = "twin world: the map has no start line spawn";
        return false;
    }
    s.requiredLaps = clone.race.progress.requiredLapCount;
    *src = s;
    return true;
}

bool BuildTwinWorldPacks(const TwinWorldSource &src, TwinWorldPacks *out, std::string *diag) {
    if (src.models == nullptr || src.definition == nullptr || out == nullptr) {
        if (diag) *diag = "twin world: missing static models or simulation definition";
        return false;
    }
    // the scene (blocks that move need the car tables of clips)
    auto t0 = std::chrono::steady_clock::now();
    auto scene = std::make_unique<sim::CudaHostScene>();
    const RaceScriptPlan *const scripts = src.definition->raceClips.scripts.get();
    const auto sr = sim::BuildCudaHostScene(*src.models, scene.get(), TwinSceneBuildLimits(), scripts);
    if (sr != sim::CudaSceneBuildResult::Success) {
        if (diag) *diag = std::string("twin world: BuildCudaHostScene failed: ") + sim::CudaSceneBuildResultName(sr);
        return false;
    }
    out->sceneMs = MsSince(t0);
    // car pack + water (fv/compile_car.cpp)
    t0 = std::chrono::steady_clock::now();
    auto cfg = std::make_unique<sim::CudaHostStaticConfiguration>();
    const auto cr = sim::BuildCudaHostStaticConfiguration(*src.definition, cfg.get());
    if (cr != sim::CudaStaticConfigurationBuildResult::Success) {
        if (diag) *diag = "twin car: BuildCudaHostStaticConfiguration failed (" + std::to_string(static_cast<unsigned>(cr)) + ")";
        return false;
    }
    std::string why;
    if (!CompileCarForceConsts(*cfg, &out->car, &why)) {
        if (diag) *diag = "twin car: " + why;
        return false;
    }
    RaceClipCars cars;
    // The forces look at how a car handles (CarForceConsts::older) only on a map with setups, which a map of another
    // environment then is, with one.
    const bool other = out->car.older != tw::model::kGeared;
    if (!CompileRaceClipCars(*cfg, other || !scene->movers.empty() || scripts != nullptr, &cars, &why)) {
        if (diag) *diag = "twin car: " + why;
        return false;
    }
    if (!CompileRaceClipShapes(*cfg, cars.cars, &out->clipShapes, &out->clipScales, &why)) {
        if (diag) *diag = "twin car shapes: " + why;
        return false;
    }
    out->clipCars = std::move(cars.constants);
    if (!out->clipCars.empty()) {
        out->clipCarOrigins = std::move(cars.cars);
        out->clipCarsAfterRespawn = std::move(cars.afterRespawn);
        if (!out->clipCarsAfterRespawn.empty()) out->clips.afterRespawn = out->clipCarsAfterRespawn.data();
        out->clipSetupsLeftAs = std::move(cars.leftAs);
        out->clipCarModelCount = cars.modelCount;
        out->clipCarModels = std::move(cars.models);
        out->clipCentreHeights = std::move(cars.centreHeights);
        if (!out->clipCarModels.empty()) {
            out->clips.models = out->clipCarModels.data();
            out->clips.centreHeights = out->clipCentreHeights.data();
        }
        out->clips.raceClockMs = cfg->raceClockMs;
        if (!out->clipShapes.empty()) {
            out->clips.shapes = out->clipShapes.data();
            out->clips.scales = out->clipScales.data();
        }
        out->clipPlan = cfg->raceClips;
        out->clipPlan.nextSetup = std::move(cars.next);
        out->clipPlan.bodySetup = std::move(cars.body);
        out->clips.cars = out->clipCars.data();
        out->clips.tables = out->clipPlan.Tables();
        out->clips.magnets = out->clipPlan.hasMagnets ? 1u : 0u;
        out->clips.waitsForStart = out->clipPlan.WaitsForStart() ? 1u : 0u;
        out->clips.resetsBeforeRespawn = out->clipPlan.resetsBeforeRespawn ? 1u : 0u;
        out->clips.carCount = static_cast<std::uint32_t>(out->clipCars.size());
        out->clips.clipCount = static_cast<std::uint32_t>(out->clipPlan.clips.size());
        out->clips.scriptByteCount = static_cast<std::uint32_t>(out->clipPlan.scriptBytes.size());
        out->clips.boxGroupCount = static_cast<std::uint32_t>(out->clipPlan.boxGroups.size());
        out->clips.carChangeCount = static_cast<std::uint32_t>(out->clipPlan.carChanges.size());
        out->clips.groupCount = static_cast<std::uint32_t>(out->clipPlan.groups.size());
    }
    if (!CompileWaterZone(*cfg, &out->water, &out->waterCells, &why)) {
        if (diag) *diag = "twin water: " + why;
        return false;
    }
    out->water.cells = out->waterCells.empty() ? nullptr : out->waterCells.data();
    out->carMs = MsSince(t0);

    // world package (fv/compile_world.cpp)
    t0 = std::chrono::steady_clock::now();
    WorldCompileInputs in;
    in.scene = scene.get();
    in.startSpawn = &src.startSpawn;
    in.requiredLaps = src.requiredLaps;
    in.shortcutMode = src.shortcutMode;
    in.config = cfg.get();
    in.includeWorldEnclosure = src.includeWorldEnclosure;
    in.excludeMovingPairCorpora = src.excludeMovingPairCorpora;
    if (!CompileWorldPack(in, &out->pack, diag)) return false;
    if (!tw::world::OpenWorldPack(out->pack, &out->view, &why, /*skipHash=*/true)) {
        if (diag) *diag = "twin world: " + why;
        return false;
    }
    // M3 collision stage: the car's ellipsoids + a BVH4 over the package (collide/tw_collide.h)
    if (!CompileCarShapes(*cfg, &out->shapes, &why)) {
        if (diag) *diag = "twin car shapes: " + why;
        return false;
    }
    // The collision stage: src.collision (c = C's noise stage, the product default; b = B's exact
    // stage, the reference), or FOREVERVALIDATOR_TWIN_COLLIDE's experiment (isa/tw_collision_choice.h).
    // B's stage is built in every case (the ISA variants and the reference tools read its options).
    namespace cch = tw::collision_choice;
    const std::string stageName = cch::Effective(src.collision == forevervalidator::TwinCollision::Exact ? cch::kExact : cch::kNoise);
    cch::Choice choice;
    if (!cch::Resolve(stageName, tw::collide::CollideOptions{}, &choice)) {
        if (diag) *diag = "twin collision: " + cch::UnknownDiagnostic(stageName);
        return false;
    }
    if (!scene->movers.empty() || scripts != nullptr) {
        if (!CompileMovingBlocks(*scene, *cfg, out->view, &out->movingBlocks, diag)) return false;
        out->clips.blocks = &out->movingBlocks.blocks;
    }
    if (!out->collision.Init(out->view, out->shapes, &why, choice.b)) {
        if (diag) *diag = "twin collision: " + why;
        return false;
    }
    if (choice.useC) {
        if (!out->collisionC.Init(out->view, out->shapes, &why, choice.c)) {
            if (diag) *diag = "twin collision (C): " + why;
            return false;
        }
    }
    if (choice.useAtlas) {
        out->collisionAtlas.reset(new tw::atlas::AtlasCollision());
        if (!out->collisionAtlas->Init(out->view, out->shapes, &why)) {
            if (diag) *diag = "twin collision (atlas): " + why;
            return false;
        }
    }
    if (out->clips.shapes != nullptr) {
        out->collisionSized = std::make_unique<cch::SizedCollision>();
        if (!out->collisionSized->Init(out->view, out->clips, choice, out->collision, out->collisionC, &why)) {
            if (diag) *diag = "twin collision (car sizes): " + why;
            return false;
        }
    }
    out->useC = choice.useC;
    if (out->clips.blocks != nullptr) {
        auto moving = std::make_unique<tw::collide::MovingCollision>();
        moving->Init(*out->StillStage(), out->collision, out->clips);
        out->collisionMoving = std::move(moving);
    }
    out->collisionName = choice.name;
    out->worldMs = MsSince(t0);

    // race map + import context
    out->race = out->view.RaceMap();
    out->race.raceClockMs = cfg->raceClockMs;
    if (!tw::race::TwRaceMapValid(out->race)) {
        if (diag) *diag = "twin race map: limits exceeded (TwRaceMapValid)";
        return false;
    }
    if (out->race.moreSlots && (!out->clipCars.empty() || out->clips.blocks != nullptr || scripts != nullptr)) {
        const bool oneSetup = out->clips.carCount == 1u && out->clips.clipCount == 0u && out->clips.groupCount == 0u &&
                              out->clips.blocks == nullptr && scripts == nullptr;   // (a car of another environment)
        const std::uint32_t most = oneSetup ? tw::race::kMaxSlotsWithSetup : tw::race::kMaxSlots;
        if (out->race.requiredCps + 1u > most) {
            if (diag) *diag = "twin race map: more than " + std::to_string(most - 1u) + " checkpoints on a map with " +
                              (oneSetup ? "a car of another environment" : "clips, moving blocks or scripts");
            return false;
        }
    }
    out->spawnIsos.resize(out->view.spawns.size());
    for (std::size_t i = 0; i < out->view.spawns.size(); ++i)
        std::memcpy(out->spawnIsos[i].data(), out->view.spawns[i].iso, sizeof out->spawnIsos[i]);
    out->spawnRots.resize(out->view.spawns.size());
    for (std::size_t i = 0; i < out->view.spawns.size(); ++i) out->spawnRots[i] = out->view.spawns[i].rot;
    if (scripts != nullptr) {
        out->scripts = CompileScriptWorld(*scene, *cfg, *out, diag);
        if (!out->scripts) return false;
    }
    tw::model::TwGoldenContext &g = out->golden;
    g = tw::model::TwGoldenContext{};
    SetSolidFeedback(out->car, &g);
    g.spawns.iso = reinterpret_cast<const std::uint32_t(*)[12]>(out->spawnIsos.data());
    g.spawns.rot = out->spawnRots.data();
    g.spawns.count = static_cast<std::uint32_t>(out->spawnIsos.size());
    g.requiredCps = out->race.requiredCps;
    g.requiredLaps = out->race.requiredLaps;
    return true;
}

std::shared_ptr<const twin::TwinWorld> BuildTwinWorld(const TwinWorldSource &src, forevervalidator::TwinPolicy policy,
                                                      const TwinWorldLabel &label, std::string *diag) {
    try {
        std::shared_ptr<TwinWorldPacks> packs(new TwinWorldPacks());   // over-aligned (CarForceConsts): aligned new
        if (!BuildTwinWorldPacks(src, packs.get(), diag)) return nullptr;
        auto impl = std::make_unique<twin::TwinWorld::Impl>();
        impl->info.mapEnvironment = label.mapEnvironment;
        impl->info.vehicleModel = label.vehicleModel;
        impl->info.policy = policy;
        impl->info.collision = src.collision;
        impl->info.collisionStage = packs->collisionName;
        impl->info.mapName = label.mapName;
        impl->info.carPackReady = true;
        impl->info.worldPackReady = true;
        impl->timeline.prestartMs = src.prestartMs;
        impl->timeline.enableRaceAfterMs = static_cast<std::int32_t>(src.prestartMs);
        impl->model.policy = twin::internal::ToStepPolicy(policy);
        impl->model.car = &packs->car;
        impl->model.clips = packs->Clips();
        impl->model.water = packs->Water();
        impl->model.race = &packs->race;
        impl->model.world = nullptr;      // step::Model::world is B's bench form; M3's stage reads packs->view
        impl->model.collision = packs->Stage();      // C's noise stage, B's exact one, or an experiment (packs->collisionName)
        impl->packs = std::move(packs);
        return twin::TwinWorldFactory::Make(std::move(impl));
    } catch (const std::bad_alloc &) {
        if (diag) *diag = "twin world: allocation failed";
        return nullptr;
    }
}

namespace {

// What a twin world is compiled from: the key it is kept under with its
// session. The models and the definition are the scene's own (a sandbox makes
// both when it loads a scenario, and its copies have the same).
std::uint64_t TwinWorldKey(const TwinWorldSource &world, forevervalidator::TwinPolicy policy) {
    std::uint64_t hash = 1469598103934665603ull;
    const auto add = [&hash](const void *data, std::size_t size) {
        const auto *bytes = static_cast<const unsigned char *>(data);
        for (std::size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
    };
    const auto collision = static_cast<int>(world.collision);
    const auto policyValue = static_cast<int>(policy);
    const unsigned char flags[3] = {world.shortcutMode, world.includeWorldEnclosure, world.excludeMovingPairCorpora};
    add(&world.prestartMs, sizeof world.prestartMs);
    add(&world.startSpawn, sizeof world.startSpawn);
    add(&world.requiredLaps, sizeof world.requiredLaps);
    add(flags, sizeof flags);
    add(&collision, sizeof collision);
    add(&policyValue, sizeof policyValue);
    return hash;
}

}  // namespace

std::shared_ptr<const twin::TwinWorld> TwinWorldOfSession(const ReplaySimulationSession &session, const TwinWorldSource &src,
                                                          forevervalidator::TwinPolicy policy, const TwinWorldLabel &label,
                                                          std::string *diag) {
    static const bool keeps = [] {
        const char *value = std::getenv("FOREVERVALIDATOR_TWIN_WORLD_CACHE");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    if (!keeps) return BuildTwinWorld(src, policy, label, diag);
    return std::static_pointer_cast<const twin::TwinWorld>(session.TwinWorldFor(
            TwinWorldKey(src, policy), [&] { return BuildTwinWorld(src, policy, label, diag); }));
}

std::shared_ptr<const twin::TwinWorld> BuildTwinWorldFromSandbox(const forevervalidator::experimental::PhysicsSandbox &loaded,
                                                                 forevervalidator::TwinPolicy policy,
                                                                 forevervalidator::TwinCollision collision,
                                                                 const TwinWorldLabel &label, std::string *diag) {
    using Access = forevervalidator::experimental::twin_test::PhysicsSandboxTwinTestAccess;
    const ReplaySimulationSession *session = Access::Session(loaded);
    const ReplaySimulationDefinition *definition = Access::Definition(loaded);
    if (session == nullptr || definition == nullptr) {
        if (diag) *diag = "twin world: the sandbox has no loaded replay or map";
        return nullptr;
    }
    auto state = loaded.CaptureState();
    if (!state) {
        if (diag) *diag = "twin world: sandbox state capture failed: " + state.Error().diagnostic;
        return nullptr;
    }
    const std::shared_ptr<const ReplaySimulationInstanceClone> clone = Access::RuntimeClone(state.Value());
    if (clone == nullptr) {
        if (diag) *diag = "twin world: the sandbox state has no runtime clone";
        return nullptr;
    }
    TwinWorldSource src;
    if (!TwinWorldSourceFromSession(*session, *definition, *clone, &src, diag)) return nullptr;
    src.collision = collision;
    src.prestartMs = Access::PrestartMs(loaded);
    return TwinWorldOfSession(*session, src, policy, label, diag);
}

bool ImportSandboxState(const twin::TwinWorld &world, const forevervalidator::experimental::PhysicsSandboxState &state,
                        tw::model::TwinState *out, std::string *diag) {
    if (world.Internal().packs->scripts != nullptr) {
        if (diag) *diag = "twin import: a map with scripts has more of a car than this state (a search follows it)";
        return false;
    }
    using Access = forevervalidator::experimental::twin_test::PhysicsSandboxTwinTestAccess;
    const std::shared_ptr<const ReplaySimulationInstanceClone> clone = Access::RuntimeClone(state);
    if (clone == nullptr) {
        if (diag) *diag = "twin import: the sandbox state has no runtime clone";
        return false;
    }
    return ImportFvClone(world, *clone, out, diag);
}

}  // namespace tw::fv
