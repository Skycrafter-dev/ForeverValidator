// The triangles around the car are collected (OptimizedCpuNearScene) as if every
// cell of every mesh in reach were asked, in the same order. A few more of the
// same meshes' triangles do no harm, since the search after it asks each again,
// but none may be missing. The scenes have meshes with needles and points, turned
// in every way, mirrored and scaled, near the origin and far from it.
//
// Arguments: a seed and the number of scenes. FOREVERVALIDATOR_CPU chooses the
// instruction set.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "engine/physics/geometry/gm_surface.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_scene.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_bounds_overlap.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_mesh_triangle_sidecar.h"
#include "simulation/runtime/replay_deterministic_execution.h"

namespace {

struct Vector {
    double x, y, z;
};
Vector operator+(Vector a, Vector b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vector operator*(Vector a, double s) { return {a.x * s, a.y * s, a.z * s}; }
GmVec3 Rounded(Vector v) {
    return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)};
}

struct Record {
    GmBoxAligned bounds;
    bool collides;
    const GmBoxAligned &Bounds(void) const { return bounds; }
};

struct Mesh {
    GmSurfMesh mesh;
    OptimizedCpuStaticMeshTriangleSidecar sidecar;
    OptimizedCpuStaticMeshTriangleHierarchyView hierarchy;
};

using Found = std::vector<std::pair<u32, u32>>;

Found FoundIn(const OptimizedCpuNearTriangleSet &set) {
    Found found;
    for (std::size_t index = 0u; index < set.Size(); ++index) {
        const OptimizedCpuNearFace &face = set.Faces().faces[index];
        if (face.ends[0u] != OptimizedCpuNearFaces::EmptyEnds) {
            found.push_back({face.recordIndex, face.cellIndex});
        }
    }
    return found;
}

}  // namespace

int main(int argc, char **argv) {
    const tmnf::simulation::DeterministicExecutionScope scope;
    const std::uint32_t seed = argc > 1 ? static_cast<std::uint32_t>(std::strtoul(argv[1], nullptr, 10)) : 1u;
    const long scenes = argc > 2 ? std::atol(argv[2]) : 1500;
    if (!OptimizedCpuEllipsoidMeshPacketAvailable()) {
        std::printf("no near triangles on this instruction set\n");
        return 0;
    }
    std::mt19937 random(seed);
    const auto uniform = [&](double low, double high) {
        return low + (high - low) * (static_cast<double>(random()) / 4294967295.0);
    };
    const auto around = [&](double size) {
        const double x = uniform(-size, size), y = uniform(-size, size), z = uniform(-size, size);
        return Vector{x, y, z};
    };
    long formerCount = 0, newCount = 0, missing = 0, large = 0, regions = 0, unusable = 0;
    for (long scene = 0; scene < scenes; ++scene) {
        const double reach = random() % 6u == 0u ? 60000.0 : random() % 2u == 0u ? 1500.0 : 30.0;
        const Vector place = around(reach);
        const double spread = uniform(5.0, 120.0);
        std::vector<std::unique_ptr<Mesh>> meshes;
        for (std::uint32_t count = 1u + random() % 6u; count > 0u; --count) {
            auto mesh = std::make_unique<Mesh>();
            std::vector<GmVec3> vertices;
            std::vector<GmSurfMeshTriangle> triangles;
            const double extent = random() % 4u == 0u ? 60.0 : uniform(1.0, 16.0);
            const double height = random() % 2u == 0u ? 0.0 : extent;
            for (std::uint32_t number = 1u + random() % (random() % 3u == 0u ? 300u : 20u); number > 0u; --number) {
                const u32 first = static_cast<u32>(vertices.size());
                const double size = random() % 8u == 0u ? extent : uniform(0.1, 4.0);
                const Vector corner = {uniform(-extent, extent), uniform(-height, height), uniform(-extent, extent)};
                Vector others[2];
                for (Vector &other : others) {
                    other = corner + Vector{uniform(-size, size), height == 0.0 ? 0.0 : uniform(-size, size), uniform(-size, size)};
                }
                if (random() % 40u == 0u) {
                    // A needle.
                    others[1] = corner * 0.5 + others[0] * 0.5 + around(std::pow(10.0, uniform(-6.0, -1.0)));
                } else if (random() % 200u == 0u) {
                    others[0] = corner + around(1.0e-6);
                    others[1] = corner + around(1.0e-6);
                }
                vertices.push_back(Rounded(corner));
                vertices.push_back(Rounded(others[0]));
                vertices.push_back(Rounded(others[1]));
                GmSurfMeshTriangle triangle;
                triangle.vertexIndex = {first, first + 1u, first + 2u};
                triangle.material = GmLocalMaterialIndex::FromIndex(0u);
                triangles.push_back(triangle);
            }
            if (mesh->mesh.SetGeometry(std::move(vertices), std::move(triangles)) &&
                mesh->sidecar.TryBuild(mesh->mesh) &&
                mesh->sidecar.TriangleHierarchyView(&mesh->hierarchy)) {
                meshes.push_back(std::move(mesh));
            } else {
                ++unusable;
            }
        }
        if (meshes.empty()) {
            continue;
        }
        std::vector<Record> records;
        std::vector<OptimizedCpuCertifiedStaticMeshPacket> packets;
        const bool hasOthers = random() % 3u == 0u;
        for (std::uint32_t count = 1u + random() % 80u; count > 0u; --count) {
            packets.push_back({});
            if (random() % 6u == 0u) {
                // One that only holds others.
                records.push_back({{Rounded(place), {1000.0f, 1000.0f, 1000.0f}}, false});
                continue;
            }
            const Mesh &mesh = *meshes[random() % meshes.size()];
            GmIso4 iso;
            const std::uint32_t kind = random() % 8u;
            if (kind < 5u) {
                constexpr float Cosines[4] = {1.0f, 0.0f, -1.0f, 0.0f};
                const float cosine = Cosines[kind % 4u], sine = Cosines[(kind + 3u) % 4u];
                iso.rotation.basisX = {cosine, 0.0f, sine};
                iso.rotation.basisY = {0.0f, 1.0f, 0.0f};
                iso.rotation.basisZ = {-sine, 0.0f, cosine};
            } else {
                double w = uniform(-1, 1), x = uniform(-1, 1), y = uniform(-1, 1), z = uniform(-1, 1);
                const double s = 1.0 / std::sqrt(w * w + x * x + y * y + z * z + 1.0e-9);
                w *= s, x *= s, y *= s, z *= s;
                iso.rotation.basisX = Rounded({1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)});
                iso.rotation.basisY = Rounded({2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)});
                iso.rotation.basisZ = Rounded({2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)});
            }
            if (hasOthers && random() % 8u == 0u) {
                // Mirrored or scaled: only for the ordinary collision.
                const float scale = random() % 2u == 0u ? -1.0f : 1.5f;
                iso.rotation.basisX = {iso.rotation.basisX.x * scale, iso.rotation.basisX.y * scale, iso.rotation.basisX.z * scale};
            }
            iso.translation = Rounded(place + around(spread));
            GmIso4 inverse;
            inverse.SetInverse(iso);
            GmBoxAligned bounds;
            bounds.SetMult(mesh.hierarchy.packetCells->bounds, iso);
            // Some have a surface that does not collide.
            records.push_back({bounds, random() % 12u != 0u});
            packets.back() = {&mesh.mesh, iso, inverse, &mesh.sidecar, mesh.hierarchy, {}};
        }
        OptimizedCpuNearScene tested;
        std::vector<unsigned char> collides;
        for (const Record &record : records) {
            collides.push_back(record.collides ? 1u : 0u);
        }
        tested.Build(records, collides, packets);
        for (int query = 0; query < 12; ++query) {
            const Vector center = place + around(spread);
            // One larger than the boxes are made for is collected by its records.
            const double times = query < 10 ? 1.0 : 5.0;
            const Vector size = {uniform(1.0, 14.0) * times, uniform(1.0, 5.0) * times, uniform(1.0, 14.0) * times};
            const GmVec3 minimum = Rounded(center + size * -1.0);
            const GmVec3 maximum = Rounded(center + size);
            // As CollectNearTriangles.
            const GmBoxAligned region = {
                {(minimum.x + maximum.x) * 0.5f, (minimum.y + maximum.y) * 0.5f, (minimum.z + maximum.z) * 0.5f},
                {(maximum.x - minimum.x) * 0.5f + 0.01f, (maximum.y - minimum.y) * 0.5f + 0.01f, (maximum.z - minimum.z) * 0.5f + 0.01f},
            };
            const auto roomAlong = [](float middle, float halfExtent) {
                return 0.01f + OptimizedCpuNearRecordLooseness * halfExtent +
                       32.0f * 1.1920929e-7f * (std::fabs(middle) + halfExtent);
            };
            const GmVec3 room = {roomAlong(region.center.x, region.halfExtents.x),
                                 roomAlong(region.center.y, region.halfExtents.y),
                                 roomAlong(region.center.z, region.halfExtents.z)};
            GmBoxAligned wideRegion = region;
            wideRegion.halfExtents.x += room.x;
            wideRegion.halfExtents.y += room.y;
            wideRegion.halfExtents.z += room.z;
            OptimizedCpuNearTriangleSet former;
            former.Reset(minimum, maximum);
            std::vector<u32> inReach;
            for (std::size_t index = 0u; index < records.size(); ++index) {
                if (!records[index].collides ||
                    !forevervalidator::simulation::OptimizedCpuStaticBoundsOverlap(wideRegion, records[index].bounds)) {
                    continue;
                }
                inReach.push_back(static_cast<u32>(index));
                const OptimizedCpuCertifiedStaticMeshPacket &mesh = packets[index];
                const OptimizedCpuNearMargins margins = OptimizedCpuNearMarginsFor(mesh.meshIso, minimum, maximum);
                if (margins.mesh == 0.0f) {
                    former.AddRecord(records[index].bounds, room, static_cast<u32>(index));
                    continue;
                }
                GmBoxAligned box;
                box.SetMult(region, mesh.meshInverse);
                const GmVec3 &meshSize = mesh.hierarchy.packetCells->bounds.halfExtents;
                const float pointMargin = margins.point * (margins.reach + 4.0f * (meshSize.x + meshSize.y + meshSize.z));
                // Of the margin, what the two ways to place the region in the
                // mesh's space may differ by.
                const float differs = 0.25f * margins.mesh;
                const auto farther = [&](GmVec3 half, float slack) {
                    const float tilt = pointMargin * slack;
                    half.x -= differs;
                    half.y -= differs;
                    half.z -= differs;
                    half.x += margins.mesh + std::min(tilt, OptimizedCpuNearLooseness * half.x);
                    half.y += margins.mesh + std::min(tilt, OptimizedCpuNearLooseness * half.y);
                    half.z += margins.mesh + std::min(tilt, OptimizedCpuNearLooseness * half.z);
                    return half;
                };
                const GmVec3 needleHalf = farther(box.halfExtents, mesh.hierarchy.slack);
                box.halfExtents = farther(box.halfExtents, std::min(mesh.hierarchy.slack, OptimizedCpuOrdinarySlack));
                std::vector<u32> numbers;
                for (std::size_t number = 0u; number < mesh.triangles->NearTriangleCount(); ++number) {
                    const OptimizedCpuStaticMeshNearTriangle &triangle = mesh.triangles->NearTriangles()[number];
                    const GmBoxAligned query = {box.center, triangle.plane.slack > OptimizedCpuOrdinarySlack ? needleHalf : box.halfExtents};
                    if (forevervalidator::simulation::OptimizedCpuStaticBoundsOverlap(query, mesh.hierarchy.packetCells[triangle.cellIndex].bounds)) {
                        numbers.push_back(static_cast<u32>(number));
                    }
                }
                if (!numbers.empty()) {
                    former.AddTriangles(static_cast<u32>(index), mesh.meshIso, mesh.triangles->NearTriangles(), numbers.data(),
                                        numbers.size(), margins);
                }
            }
            OptimizedCpuNearTriangleSet collected;
            collected.Reset(minimum, maximum);
            ++regions;
            if (OptimizedCpuNearScene::IsFor(region)) {
                tested.Collect(minimum, maximum, region, room, records, &collected);
            } else {
                ++large;
                tested.CollectFrom(inReach, minimum, maximum, region, room, records, &collected);
            }
            const Found before = FoundIn(former);
            const Found now = FoundIn(collected);
            formerCount += static_cast<long>(before.size());
            newCount += static_cast<long>(now.size());
            // Every one of the former, in the order of the new ones.
            std::size_t at = 0u;
            for (const auto &one : before) {
                std::size_t next = at;
                while (next < now.size() && now[next] != one) {
                    ++next;
                }
                if (next == now.size()) {
                    ++missing;
                } else {
                    at = next + 1u;
                }
            }
        }
    }
    std::printf("seed %u, %ld scenes: %ld regions, %ld large ones, %ld triangles by asking every cell, %ld now, %ld missing, %ld meshes not usable\n",
                seed, scenes, regions, large, formerCount, newCount, missing, unusable);
    return missing == 0 && large > 0 && formerCount > 0 && newCount < formerCount + formerCount / 4 ? 0 : 1;
}
