// Scenes and cars for the tests of the search core's map table (cuda_map_table_tests.cpp, cuda_map_fill_tests.cpp): made here, no game files.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "engine/core/cmw_nod.h"
#include "engine/physics/geometry/gm_surface.h"
#include "engine/physics/geometry/plug_surface.h"
#include "engine/rendering/plug_tree.h"
#include "engine/resources/static_solid_asset.h"
#include "engine/scene/plug_solid.h"
#include "engine/scene/static_scene_model.h"
#include "simulation/backends/cuda/core/map_fill.h"
#include "simulation/backends/cuda/cuda_collision.cuh"
#include "simulation/backends/cuda/cuda_scene_storage.h"
#include "simulation/runtime/replay_deterministic_execution.h"

namespace {

using namespace forevervalidator::simulation;
using namespace nearlist;
namespace cd = cuda::collision::detail;
using V = TableMaker::V;

std::mt19937 gRandom;
inline double Uniform(double low, double high) { return low + (high - low) * (static_cast<double>(gRandom()) / 4294967296.0); }
inline bool OneIn(std::uint32_t n) { return gRandom() % n == 0u; }
inline V Around(double size) { const double x = Uniform(-size, size), y = Uniform(-size, size), z = Uniform(-size, size); return {x, y, z}; }
inline GmVec3 Rounded(V v) { return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)}; }
inline V Plus(V a, V b) { return TableMaker::Plus(a, b); }
inline V Minus(V a, V b) { return TableMaker::Minus(a, b); }
inline V Times(V a, double s) { return TableMaker::Times(a, s); }
inline double Dot(V a, V b) { return TableMaker::Dot(a, b); }
inline double Axis(const V &v, int a) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }
inline float Axis(const GmVec3 &v, int a) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }

inline GmMat3 Turned(double q0, double q1, double q2, double q3) {
    const double s = 1.0 / std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 + 1.0e-30), x = q0 * s, y = q1 * s, z = q2 * s, w = q3 * s;
    return {Rounded({1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)}), Rounded({2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)}),
            Rounded({2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)})};
}

// A mesh as a solid with one collision surface.
inline StaticSolidPrototype Solid(std::vector<GmVec3> vertices) {
    std::vector<GmSurfMeshTriangle> triangles;
    for (u32 first = 0u; first + 2u < vertices.size(); first += 3u) {
        GmSurfMeshTriangle triangle;
        triangle.vertexIndex = {first, first + 1u, first + 2u};
        triangle.material = GmLocalMaterialIndex::FromIndex(0u);
        triangles.push_back(triangle);
    }
    auto mesh = std::make_unique<GmSurfMesh>();
    if (!mesh->SetGeometry(std::move(vertices), std::move(triangles))) return {};
    CMwNodRef<CPlugSurfaceGeom> geometry = MakeMwNod<CPlugSurfaceGeom>();
    geometry->SetGmSurf(std::move(mesh));
    geometry->ComputeBoundingBox();
    CMwNodRef<CPlugSurface> surface = MakeMwNod<CPlugSurface>();
    surface->SetGeometry(geometry.Get());
    auto root = std::make_unique<CPlugTree>();
    root->SetCollisionEnabled(true);
    root->SetSurface(surface.Get());
    CMwNodRef<CPlugSolid> solid = MakeMwNod<CPlugSolid>();
    solid->SetOwnedTree(std::move(root), 1);
    return StaticSolidPrototype(solid.Get());
}

inline std::vector<GmVec3> Mesh(std::uint32_t kind) {
    std::vector<GmVec3> vertices;
    const auto add = [&](V a, V b, V c) { for (const V &v : {a, b, c}) vertices.push_back(Rounded(v)); };
    if (kind == 0u) {   // a road that rises and falls, with a step along each side
        const double wave = OneIn(2u) ? 0.0 : Uniform(0.0, 2.0), side = Uniform(4.0, 16.0), step = Uniform(0.05, 1.0);
        const auto at = [&](int x, int z) { return V{x * side - 2.0 * side, wave * std::sin(z * 0.7), z * side - 2.0 * side}; };
        for (int z = 0; z < 4; ++z) {
            for (int x = 0; x < 4; ++x) { add(at(x, z), at(x, z + 1), at(x + 1, z)); add(at(x + 1, z), at(x, z + 1), at(x + 1, z + 1)); }
            for (const int x : {0, 4}) { const V a = at(x, z), b = at(x, z + 1), up{0.0, step, 0.0}; add(a, b, Plus(a, up)); add(Plus(a, up), b, Plus(b, up)); }
        }
    } else {   // loose triangles
        const double extent = Uniform(2.0, 16.0), height = OneIn(2u) ? 0.0 : 0.5 * extent;
        for (std::uint32_t number = 8u + gRandom() % 60u; number != 0u; --number) {
            const double size = OneIn(8u) ? extent : Uniform(0.1, 4.0);
            const V corner = {Uniform(-extent, extent), Uniform(-height, height), Uniform(-extent, extent)};
            V others[2];
            for (V &other : others) other = Plus(corner, {Uniform(-size, size), height == 0.0 ? 0.0 : Uniform(-size, size), Uniform(-size, size)});
            if (OneIn(12u)) others[1] = Plus(Plus(Times(corner, 0.5), Times(others[0], 0.5)), Around(std::pow(10.0, Uniform(-4.0, -1.0))));   // (a needle)
            add(corner, others[0], others[1]);
        }
    }
    return vertices;
}

inline bool PackedScene(V place, std::vector<std::uint64_t> &packed, std::uint32_t models = 24u, double spread = 50.0) {
    StaticSceneModelCollection collection;
    for (std::uint32_t number = 0u; number < models; ++number) {
        GmIso4 at;
        at.SetIdentity();
        if (number % 4u != 3u) {
            constexpr float Cosines[4] = {1.0f, 0.0f, -1.0f, 0.0f};
            const std::uint32_t quarter = gRandom() % 4u;
            const float cosine = Cosines[quarter], sine = Cosines[(quarter + 3u) % 4u];
            at.rotation = {{cosine, 0.0f, sine}, {0.0f, 1.0f, 0.0f}, {-sine, 0.0f, cosine}};
        } else {
            at.rotation = Turned(Uniform(-1, 1), Uniform(-1, 1), Uniform(-1, 1), Uniform(-1, 1));
        }
        at.translation = Rounded(Plus(place, {Uniform(-spread, spread), Uniform(-10.0, 10.0), Uniform(-spread, spread)}));
        StaticSceneModel model(Solid(Mesh(number % 3u == 0u ? 0u : 1u)), at, StaticScenePurpose::Environment);
        CHmsItem::Properties properties;
        properties.collisionGroup = CHmsItem::ECollisionGroup_Static;
        properties.collisionStatic = true;
        model.SetItemProperties(properties);
        if (!collection.Add(std::move(model))) return false;
    }
    CudaHostScene scene;
    std::vector<std::byte> bytes;
    CudaPackedSceneHeader header;
    if (BuildCudaHostScene(collection, &scene) != CudaSceneBuildResult::Success || !PackCudaScene(scene, &bytes, &header)) return false;
    packed.assign((bytes.size() + 7u) / 8u, 0u);
    std::memcpy(packed.data(), bytes.data(), bytes.size());
    return true;
}

// What MakeCar reads of a configuration: the wheels' places and the shapes.
std::vector<std::uint64_t> Configuration(bool other) {
    const std::uint32_t bodies = other ? 3u : 4u, count = bodies + 4u;
    std::vector<std::uint64_t> packed((sizeof(CudaPackedStaticConfigurationHeader) + 15u) / 16u * 2u + count * sizeof(CudaVehicleCollisionShape) / 8u + 1u);
    CudaPackedStaticConfigurationHeader header;
    header.collisionShapes.offset = (sizeof header + 15u) / 16u * 16u;
    header.collisionShapes.count = count;
    header.tuning.contactResponse.singleMaterial = EPlugSurfaceMaterialId_Count;
    std::vector<CudaVehicleCollisionShape> shapes(count);
    const GmVec3 places[4] = {{0.0f, 0.45f, 0.1f}, {0.0f, 0.75f, -0.4f}, {0.0f, 0.4f, 1.6f}, {0.0f, 0.55f, -1.7f}}, halves[4] = {{0.75f, 0.32f, 1.9f}, {0.5f, 0.36f, 0.9f}, {0.8f, 0.25f, 0.6f}, {0.7f, 0.3f, 0.5f}};
    for (std::uint32_t i = 0u; i < count; ++i) {
        CudaVehicleCollisionShape &shape = shapes[i];
        shape.traversalOrder = shape.archiveOrder = i;
        shape.localPose.SetIdentity(); shape.bodyPose.SetIdentity();
        shape.surfaceType = static_cast<std::uint32_t>(GmSurf::EGmSurfType::Ellipsoid);
        if (i >= bodies) {
            const std::uint32_t wheel = i - bodies;
            shape.wheelIndex = wheel;
            shape.localBounds.halfExtents = other ? GmVec3{0.42f, 0.42f, 0.42f} : GmVec3{0.2f, 0.36f, 0.36f};
            if (other) shape.surfaceType = static_cast<std::uint32_t>(GmSurf::EGmSurfType::Sphere);
            header.wheels.wheels[wheel].restSurfacePose.SetIdentity();
            header.wheels.wheels[wheel].restSurfacePose.translation = {wheel % 2u == 0u ? 0.85f : -0.85f, 0.36f, wheel < 2u ? 1.7f : -1.3f};
            continue;
        }
        const double turn = i == 0u ? 0.0 : Uniform(-0.12, 0.12);
        shape.localPose.rotation = Turned(std::sin(0.5 * turn), 0.0, 0.0, std::cos(0.5 * turn));
        shape.localPose.translation = places[i];
        shape.localBounds.halfExtents = halves[i];
        shape.bodyPose = shape.localPose;
    }
    if (other) for (const std::uint32_t i : {0u, 1u}) {   // (they hang on the third one)
        shapes[i].parentShapeIndex = 2u;
        shapes[i].bodyPose = cd::Compose(shapes[i].localPose, shapes[2].bodyPose);
    }
    std::memcpy(static_cast<void *>(packed.data()), static_cast<const void *>(&header), sizeof header);
    std::memcpy(reinterpret_cast<std::byte *>(packed.data()) + header.collisionShapes.offset, shapes.data(), count * sizeof shapes[0]);
    return packed;
}

}  // namespace
