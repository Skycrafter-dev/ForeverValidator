// The collision grid the exact GPU engines walk, built from synthetic solids (no game files): a fixed corpus whose
// item is not static (the Stadium's flags) is in it, ahead of its group's static tree as in the CPU's detection, and
// a shape away from it passes it with one box test.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

#include "engine/core/cmw_nod.h"
#include "engine/game/game_ctn_block.h"
#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/physics/dynamics/hms_item.h"
#include "engine/physics/dynamics/scaled_corpus_location.h"
#include "engine/physics/geometry/gm_surface.h"
#include "engine/physics/geometry/plug_surface.h"
#include "engine/rendering/plug_tree.h"
#include "engine/resources/static_solid_asset.h"
#include "engine/scene/plug_solid.h"
#include "engine/scene/replay_static_scene_corpuses.h"
#include "engine/scene/static_scene_model.h"
#include "engine/scene/tmunlimiter_motion.h"
#include "simulation/backends/cuda/cuda_scene_layout.h"
#include "simulation/backends/cuda/cuda_scene_storage.h"

namespace {

using namespace forevervalidator::simulation;

int g_fail = 0;

void Check(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

struct Box {
    GmVec3 center;
    GmVec3 halfExtents;
};

// A solid with one collision box per child of its root.
StaticSolidPrototype Solid(const std::vector<Box> &boxes) {
    auto root = std::make_unique<CPlugTree>();
    root->SetCollisionEnabled(true);
    for (const Box &box : boxes) {
        auto shape = std::make_unique<GmSurfBox>();
        shape->center = box.center;
        shape->halfExtents = box.halfExtents;
        CMwNodRef<CPlugSurfaceGeom> geometry = MakeMwNod<CPlugSurfaceGeom>();
        geometry->SetGmSurf(std::move(shape));
        geometry->ComputeBoundingBox();
        CMwNodRef<CPlugSurface> surface = MakeMwNod<CPlugSurface>();
        surface->SetGeometry(geometry.Get());
        auto child = std::make_unique<CPlugTree>();
        child->SetCollisionEnabled(true);
        child->SetSurface(surface.Get());
        root->AddOwnedChild(std::move(child));
    }
    CMwNodRef<CPlugSolid> solid = MakeMwNod<CPlugSolid>();
    solid->SetOwnedTree(std::move(root), 1);
    return StaticSolidPrototype(solid.Get());
}

StaticSceneModel Model(const std::vector<Box> &boxes, bool collisionStatic) {
    GmIso4 identity;
    identity.SetIdentity();
    StaticSceneModel model(Solid(boxes), identity, StaticScenePurpose::Environment);
    CHmsItem::Properties properties;
    properties.collisionGroup = CHmsItem::ECollisionGroup_Static;
    properties.collisionStatic = collisionStatic;
    model.SetItemProperties(properties);
    return model;
}

struct Walk {
    std::vector<std::uint32_t> surfaces;   // reached, in order
    std::uint32_t tests = 0u;              // box tests
};

// The device's walk of a group's cells (cuda_collision.cuh).
Walk Visit(const CudaHostScene &scene, std::uint32_t group, const GmBoxAligned &query) {
    Walk walk;
    const CudaSceneAccelerationRange range = scene.accelerationGroups[group - 1u];
    for (std::uint32_t index = 0u; index < range.cellCount;) {
        const CudaSceneAccelerationCell &cell = scene.accelerationCells[range.firstCell + index];
        ++walk.tests;
        if (!query.TestInter(cell.bounds)) {
            index += cell.subtreeEntryCount;
            continue;
        }
        ++index;
        if (cell.surfaceIndex != UINT32_MAX) walk.surfaces.push_back(cell.surfaceIndex);
    }
    return walk;
}

GmBoxAligned Query(const GmVec3 &center, float halfExtent) {
    return GmBoxAligned::FromCenterHalfExtents(center, {halfExtent, halfExtent, halfExtent});
}

CudaHostScene Build(std::initializer_list<std::pair<std::vector<Box>, bool>> corpora) {
    StaticSceneModelCollection models;
    for (const auto &corpus : corpora) Check(models.Add(Model(corpus.first, corpus.second)), "store the model");
    CudaHostScene scene;
    const CudaSceneBuildResult result = BuildCudaHostScene(models, &scene);
    Check(result == CudaSceneBuildResult::Success, CudaSceneBuildResultName(result));
    Check(scene.Valid(), "the scene is valid");
    return scene;
}

// Blocks that move: ahead of the static tree, their links and keys with them,
// and their boxes around every place they go through.
void Movers() {
    auto motion = std::make_shared<TMUnlimiterMotion>();
    motion->wave = TMUnlimiterMotion::Wave::Sine;
    motion->keys = {{0u, {}, {}},
                    {700u, {50.0f, 0.0f, -20.0f}, {0.0f, 170.0f, 0.0f}},
                    {900u, {50.0f, 30.0f, -20.0f}, {0.0f, 170.0f, 0.0f}},
                    {2100u, {0.0f, 30.0f, 10.0f}, {40.0f, -90.0f, 200.0f}}};
    GmIso4 placed;
    placed.SetIdentity();
    placed.RotateY(0.7f);
    placed.translation = {320.0f, 48.0f, 96.0f};
    const std::vector<Box> still = {{{0.0f, 0.0f, 0.0f}, {16.0f, 4.0f, 16.0f}}};
    const std::vector<Box> moving = {{{16.0f, 4.0f, 16.0f}, {16.0f, 4.0f, 16.0f}},
                                     {{3.0f, 9.0f, 30.0f}, {1.0f, 2.0f, 0.5f}}};
    StaticSceneModel mover(Solid(moving), placed, StaticScenePurpose::Environment);
    CHmsItem::Properties properties;
    properties.collisionGroup = CHmsItem::ECollisionGroup_Static;
    properties.collisionStatic = true;
    mover.SetItemProperties(properties);
    mover.SetMover({motion, placed});
    StaticSceneModelCollection models;
    Check(models.Add(Model(still, true)) && models.Add(std::move(mover)), "store the models");
    CudaHostScene scene;
    Check(BuildCudaHostScene(models, &scene) == CudaSceneBuildResult::Success && scene.Valid(), "a scene with a mover");
    Check(scene.movers.size() == 1u && scene.motionKeys.size() == 4u && scene.surfaceMotions.size() == scene.surfaces.size(),
          "the mover and its keys");
    if (scene.surfaceMotions.size() != 3u) return;
    Check(scene.surfaceMotions[0].mover == CudaSceneSurfaceMotion::Still && scene.surfaceMotions[1].mover == 0u &&
                  scene.surfaceMotions[2].mover == 0u,
          "which surfaces move");
    Check(!scene.actors[1].itemProperties.collisionStatic, "a mover is not static");
    Check(Visit(scene, 4u, Query({0.0f, 0.0f, 0.0f}, 5000.0f)).surfaces == std::vector<std::uint32_t>({1u, 2u, 0u}),
          "a mover comes before what stands still");
    bool inside = true;
    for (std::uint32_t clock = 0u; clock < 2100u; clock += 7u) {
        const GmIso4 location = TMUnlimiterMovedLocation(*motion, placed, clock);
        for (std::uint32_t surface = 1u; surface < 3u; ++surface) {
            GmBoxAligned now;
            now.SetMult(scene.surfaces[surface].localBounds, location);
            const GmBoxAligned &all = scene.surfaces[surface].worldBounds;
            inside = inside &&
                    std::fabs(now.center.x - all.center.x) + now.halfExtents.x <= all.halfExtents.x &&
                    std::fabs(now.center.y - all.center.y) + now.halfExtents.y <= all.halfExtents.y &&
                    std::fabs(now.center.z - all.center.z) + now.halfExtents.z <= all.halfExtents.z;
        }
    }
    Check(inside, "a mover's box holds it at any time");
    std::vector<std::byte> bytes;
    CudaPackedSceneHeader header;
    Check(PackCudaScene(scene, &bytes, &header) && header.movers.count == 1u && header.motionKeys.count == 4u &&
                  header.surfaceMotions.count == 3u,
          "the mover in the device's scene");
    CudaHostScene without = Build({{still, true}});
    Check(PackCudaScene(without, &bytes, &header) && header.movers.count == 0u && header.surfaceMotions.count == 0u,
          "a map without movers holds nothing of them");
}

bool Same(const GmVec3 &a, const GmVec3 &b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

bool Same(const GmIso4 &a, const GmIso4 &b) {
    return Same(a.rotation.basisX, b.rotation.basisX) && Same(a.rotation.basisY, b.rotation.basisY) &&
           Same(a.rotation.basisZ, b.rotation.basisZ) && Same(a.translation, b.translation);
}

// A script puts a block somewhere else and lets it go: one that moves by itself is back where its clock has it, not
// where the map placed it. Restoring a race does this.
void ScriptLetsMoverGo() {
    auto motion = std::make_shared<TMUnlimiterMotion>();
    motion->keys = {{0u, {}, {}}, {1000u, {50.0f, 0.0f, -20.0f}, {0.0f, 170.0f, 0.0f}}};
    GmIso4 placed;
    placed.SetIdentity();
    placed.translation = {320.0f, 48.0f, 96.0f};
    GmIso4 elsewhere = placed;
    elsewhere.translation = {10.0f, 20.0f, 30.0f};
    const std::vector<Box> box = {{{0.0f, 0.0f, 0.0f}, {16.0f, 4.0f, 16.0f}}};
    StaticSceneModel model(Solid(box), placed, StaticScenePurpose::PlacedBlock);
    model.SetMover({motion, placed});
    ReplayStaticCorpus mover;
    Check(mover.Configure(model) && mover.Moves(), "a block that moves");
    mover.MoveTo(400u);
    const GmIso4 moved = TMUnlimiterMovedLocation(*motion, placed, 400u);
    Check(!Same(moved, placed) && Same(mover.Corpus().LocalLocation(), moved), "the block where its clock has it");
    mover.SetLocation(&elsewhere);
    Check(Same(mover.Corpus().LocalLocation(), elsewhere), "the block where a script puts it");
    mover.SetLocation(nullptr);
    Check(Same(mover.Corpus().LocalLocation(), moved), "a block that a script lets go is back where its clock has it");
}

// Blocks with a scale (TMUnlimiter): their surfaces lie where the CPU's static tree has them, to the last digit.
void ScaledBlocks() {
    const auto leaf = [](const Box &box) {
        auto shape = std::make_unique<GmSurfBox>();
        shape->center = box.center;
        shape->halfExtents = box.halfExtents;
        CMwNodRef<CPlugSurfaceGeom> geometry = MakeMwNod<CPlugSurfaceGeom>();
        geometry->SetGmSurf(std::move(shape));
        geometry->ComputeBoundingBox();
        CMwNodRef<CPlugSurface> surface = MakeMwNod<CPlugSurface>();
        surface->SetGeometry(geometry.Get());
        auto tree = std::make_unique<CPlugTree>();
        tree->SetCollisionEnabled(true);
        tree->SetSurface(surface.Get());
        return tree;
    };
    // One part turned twice, one turned a little and one as it is.
    GmIso4 turned;
    turned.SetIdentity();
    turned.RotateY(0.6f);
    turned.translation = {3.0f, 1.0f, -7.0f};
    auto inner = leaf({{1.0f, 2.0f, 3.0f}, {4.0f, 1.0f, 2.0f}});
    inner->SetLocation(turned);
    auto outer = leaf({{0.0f, 1.0f, 0.0f}, {3.0f, 0.5f, 6.0f}});
    outer->SetLocation(turned);
    outer->AddOwnedChild(std::move(inner));
    auto root = std::make_unique<CPlugTree>();
    root->SetCollisionEnabled(true);
    root->AddOwnedChild(std::move(outer));
    root->AddOwnedChild(leaf({{16.0f, 4.0f, 16.0f}, {16.0f, 4.0f, 16.0f}}));
    CMwNodRef<CPlugSolid> solid = MakeMwNod<CPlugSolid>();
    solid->SetOwnedTree(std::move(root), 1);
    solid->CollisionTree()->UpdateBoundingBox(1u);

    GmIso4 placed;
    placed.SetIdentity();
    placed.translation = {320.0f, 48.0f, 96.0f};
    ScaledCorpusLocation scaled;
    scaled.location = placed;
    scaled.sign = {1.0f, 1.0f, -1.0f};
    GmIso4 aside;
    aside.SetIdentity();
    aside.RotateY(1.1f);
    scaled.rotation = aside.rotation;

    for (const bool scales : {false, true}) {
        scaled.location.rotation = placed.rotation;
        if (scales) {
            scaled.location.rotation.basisX.x = 1.5f;
            scaled.location.rotation.basisY.y = 0.3f;
            scaled.location.rotation.basisZ.z = 2.2f;
        }
        for (const bool turnsAll : {false, true}) {
            for (const bool boxesAgain : {false, true}) {
                scaled.turnsAll = turnsAll;
                scaled.boxesAgain = boxesAgain;
                StaticSceneModel model(StaticSolidPrototype(solid.Get()), placed, StaticScenePurpose::Environment);
                CHmsItem::Properties properties;
                properties.collisionGroup = CHmsItem::ECollisionGroup_Static;
                properties.collisionStatic = true;
                model.SetItemProperties(properties);
                model.SetScaledLocation(scaled);
                CMwNodRef<CPlugSolid> instance = model.Prototype().CreateInstance();
                CHmsCorpus corpus;
                corpus.SetScaledLocation(scaled);
                std::vector<CHmsCollisionManager::SColOctreeCell> cells;
                CHmsCollisionManager::SGroup group;
                group.AddStaticSurfacesFromTree(&corpus, instance->CollisionTree(), scaled.location, nullptr, cells);
                StaticSceneModelCollection models;
                Check(models.Add(std::move(model)), "store the scaled model");
                CudaHostScene scene;
                Check(BuildCudaHostScene(models, &scene) == CudaSceneBuildResult::Success && scene.Valid(),
                      "a scene with a scaled block");
                Check(cells.size() == 3u && scene.surfaces.size() == cells.size(), "every part of the scaled block");
                bool same = scene.surfaces.size() == cells.size();
                for (std::size_t index = 0u; same && index < cells.size(); ++index) {
                    const GmIso4 &ours = scene.surfaces[index].localToWorld;
                    const GmIso4 &game = cells[index].SurfaceData().location;
                    same = Same(ours.rotation.basisX, game.rotation.basisX) &&
                           Same(ours.rotation.basisY, game.rotation.basisY) &&
                           Same(ours.rotation.basisZ, game.rotation.basisZ) &&
                           Same(ours.translation, game.translation) &&
                           Same(scene.surfaces[index].worldBounds.center, cells[index].Bounds().center) &&
                           Same(scene.surfaces[index].worldBounds.halfExtents, cells[index].Bounds().halfExtents);
                }
                Check(same, "a scaled block lies where the CPU has it");
            }
        }
    }
}

}  // namespace

int main() {
    // two blocks on the ground and, high above, three flags; the second block reaches up to the last flag
    const std::vector<Box> firstBlock = {{{0.0f, 0.0f, 0.0f}, {16.0f, 4.0f, 16.0f}}};
    const std::vector<Box> tallBlock = {{{400.0f, 100.0f, 0.0f}, {16.0f, 110.0f, 16.0f}}};
    const std::vector<Box> flags = {{{0.0f, 210.0f, 300.0f}, {4.0f, 3.0f, 0.5f}},
                                    {{-300.1f, 205.3f, 0.7f}, {4.0f, 3.0f, 0.5f}},
                                    {{400.0f, 207.0f, 0.0f}, {4.0f, 3.0f, 0.5f}}};
    const CudaHostScene scene = Build({{firstBlock, true}, {flags, false}, {tallBlock, true}});
    Check(scene.surfaces.size() == 5u, "every surface is flattened");   // 0: first block, 1..3: flags, 4: tall block

    const auto everything = Visit(scene, 4u, Query({0.0f, 0.0f, 0.0f}, 5000.0f)).surfaces;
    Check(everything.size() == 5u && std::equal(everything.begin(), everything.begin() + 3,
                                                std::vector<std::uint32_t>{1u, 2u, 3u}.begin()),
          "the corpus that is not static comes first, its surfaces in order");
    Check(everything.size() == 5u && std::count(everything.begin() + 3, everything.end(), 0u) == 1 &&
                  std::count(everything.begin() + 3, everything.end(), 4u) == 1,
          "the static tree follows with each of its surfaces once");
    Check(Visit(scene, 4u, Query({-300.0f, 205.0f, 0.0f}, 1.0f)).surfaces == std::vector<std::uint32_t>{2u},
          "a shape at a flag meets that flag");
    Check(Visit(scene, 4u, Query({400.0f, 207.0f, 0.0f}, 1.0f)).surfaces == std::vector<std::uint32_t>{3u, 4u},
          "a shape at a flag and a block meets the flag first");

    const CudaHostScene blocks = Build({{firstBlock, true}, {tallBlock, true}});
    const GmBoxAligned ground = Query({0.0f, 5.0f, 0.0f}, 2.0f);
    const Walk with = Visit(scene, 4u, ground), without = Visit(blocks, 4u, ground);
    Check(with.surfaces == std::vector<std::uint32_t>{0u} && without.surfaces == std::vector<std::uint32_t>{0u},
          "a shape on the ground meets its block only");
    Check(with.tests == without.tests + 1u, "a shape away from the flags passes them with one box test");
    Check(blocks.accelerationGroups[3].cellCount + 4u == scene.accelerationGroups[3].cellCount,
          "a group without such a corpus keeps its static tree alone");

    const CudaHostScene only = Build({{flags, false}});
    Check(Visit(only, 4u, Query({0.0f, 210.0f, 300.0f}, 1.0f)).surfaces == std::vector<std::uint32_t>{0u},
          "a group with nothing static still has its other corpora");

    Movers();
    ScriptLetsMoverGo();
    ScaledBlocks();

    std::printf("%s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
