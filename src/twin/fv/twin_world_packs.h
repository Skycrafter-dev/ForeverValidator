// The immutable packs a TwinWorld owns (FV-free; built by
// fv/twin_world_build.cpp from an FV session, read by api/ and step/).
//
//   world   M2 world package (world/tw_world_pack.h) and its view
//   car     CarForceConsts (fv/compile_car.cpp, M4)
//   water   WaterZone over `waterCells` (fv/compile_car.cpp CompileWaterZone)
//   race    TwRaceMap pointing into the world package (race/tw_race.h)
//   collision  M3 ExactCollision over the world package + CarShapes (fv/compile_car_shapes.cpp)
//   golden  the import context (model/tw_state_golden.h): the car's fs/lds
//           pairs and the spawn table's iso words (spawnIsos)
//
// Everything points into this object: keep it alive (TwinWorld::Impl holds
// it by shared_ptr) and never copy it.
#ifndef TW_FV_TWIN_WORLD_PACKS_H
#define TW_FV_TWIN_WORLD_PACKS_H

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "car_force_consts.h"
#include "compile_car.h"
#include "compile_moving_blocks.h"
#include "engine/game/race_clip_plan.h"
#include "race_clip_cars.h"
#include "atlas_stage.h"
#include "cc_stage.h"
#include "tw_moving_stage.h"
#include "tw_sized_collision.h"
#include "tw_collide.h"
#include "tw_race.h"
#include "tw_state_golden.h"
#include "tw_world_pack.h"

namespace tw::fv {

struct ScriptWorld;   // twin_script_physics.h

struct TwinWorldPacks {
    TwinWorldPacks() = default;
    TwinWorldPacks(const TwinWorldPacks &) = delete;
    TwinWorldPacks &operator=(const TwinWorldPacks &) = delete;

    tw::world::WorldPack pack;
    tw::world::WorldPackView view;
    tw::model::CarForceConsts car{};
    // A map whose clips or triggers change the car: its cars (cars[0] == car) and the plan the tables point into
    std::vector<tw::model::CarForceConsts> clipCars;
    std::vector<std::uint8_t> clipCarModels;            // TwinRaceClips::models, centreHeights and RaceClipCars::leftAs
    std::vector<float> clipCentreHeights;
    std::vector<std::uint32_t> clipSetupsLeftAs;
    std::size_t clipCarModelCount = 1u;
    std::vector<RaceClipCars::Car> clipCarOrigins;      // of each: the setups in the plan that it is made of
    std::vector<std::uint32_t> clipCarsAfterRespawn;    // of each; none: always cars[0]
    std::vector<tw::collide::CarShapes> clipShapes;   // one of clipCars each when their sizes differ, else none
    std::vector<float> clipScales;
    RaceClipPlan clipPlan;
    MovingBlockTables movingBlocks;   // blocks that move, else empty
    tw::model::TwinRaceClips clips{};
    tw::model::WaterZone water{};
    std::vector<std::uint8_t> waterCells;
    tw::race::TwRaceMap race{};
    std::vector<std::array<std::uint32_t, 12>> spawnIsos;
    std::vector<std::uint32_t> spawnRots;   // race::TwSpawn::rot
    tw::model::TwGoldenContext golden{};
    // M3 collision stage over `view` (collide/tw_collide.h) and the car's ellipsoids
    tw::collide::CarShapes shapes{};
    tw::collide::ExactCollision collision;
    // Architect C's stage over the same view and shapes: the product default ("c", noise-level narrow
    // phase), or a C experiment (c-exact, ...); B's `collision` above is the reference ("b"). See Stage()
    // and isa/tw_collision_choice.h.
    tw::collide_c::CcCollision collisionC;
    bool useC = false;
    std::string collisionName;   // the stage's name (tw_collision_choice.h)
    std::unique_ptr<tw::atlas::AtlasCollision> collisionAtlas;   // E's atlas stage ("atlas", gen2 S1)
    std::unique_ptr<tw::collision_choice::SizedCollision> collisionSized;   // clipShapes: that stage for each size
    std::unique_ptr<tw::collide::MovingCollision> collisionMoving;   // movingBlocks: that stage and the blocks that move
    const tw::step::CollisionStage *Stage() const { return collisionMoving ? collisionMoving.get() : StillStage(); }
    const tw::step::CollisionStage *StillStage() const {   // of what stands still
        if (collisionSized) return collisionSized.get();
        if (collisionAtlas) return collisionAtlas.get();
        return useC ? static_cast<const tw::step::CollisionStage *>(&collisionC) : static_cast<const tw::step::CollisionStage *>(&collision);
    }
    // A map of version 2.0 with scripts: a car there is more than its TwinState, and only ScriptPhysics moves it.
    std::shared_ptr<const ScriptWorld> scripts;
    // compile cost (informative)
    double sceneMs = 0.0, worldMs = 0.0, carMs = 0.0;

    const tw::model::WaterZone *Water() const { return water.enabled ? &water : nullptr; }
    const tw::model::TwinRaceClips *Clips() const { return clipCars.empty() ? nullptr : &clips; }
};

}  // namespace tw::fv

#endif
