// The collision grid the exact GPU engines walk, built from synthetic solids (no game files): a fixed corpus whose
// item is not static (the Stadium's flags) is in it, ahead of its group's static tree as in the CPU's detection, and
// a shape away from it passes it with one box test.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

#include "engine/core/cmw_nod.h"
#include "engine/physics/dynamics/hms_item.h"
#include "engine/physics/geometry/gm_surface.h"
#include "engine/physics/geometry/plug_surface.h"
#include "engine/rendering/plug_tree.h"
#include "engine/resources/static_solid_asset.h"
#include "engine/scene/plug_solid.h"
#include "engine/scene/static_scene_model.h"
#include "simulation/backends/cuda/cuda_scene_layout.h"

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

    std::printf("%s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
