// The search among the triangles near the car leaves out no triangle that an
// ellipsoid touches.
//
// The contact test asks that of the contacts, whose own arithmetic already
// decides what just touches. Here double precision does: a car's eight
// ellipsoids are put where one of them just reaches a triangle, from in front of
// its plane, by its face, an edge or a corner. Each pair that touches has to be
// among those found, in all kinds of places, turns and sizes that maps have.
// How many more are found is only told.
//
//   [FIRST_SEED SCENES]
//
// FOREVERVALIDATOR_CPU chooses the instruction set, once for a process.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "engine/physics/geometry/gm_surface.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_mesh_triangle_sidecar.h"
#include "simulation/runtime/replay_deterministic_execution.h"

namespace {

struct Vector {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};
Vector operator+(const Vector &a, const Vector &b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vector operator-(const Vector &a, const Vector &b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vector operator*(const Vector &a, double factor) { return {a.x * factor, a.y * factor, a.z * factor}; }
double Dot(const Vector &a, const Vector &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vector Cross(const Vector &a, const Vector &b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
Vector Unit(const Vector &a) {
    const double length = std::sqrt(Dot(a, a));
    return length > 0.0 ? a * (1.0 / length) : Vector{0.0, 1.0, 0.0};
}
Vector FromGame(const GmVec3 &a) { return {a.x, a.y, a.z}; }
GmVec3 ToGame(const Vector &a) {
    return {static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(a.z)};
}

using Random = std::mt19937_64;
double Between(Random &random, double low, double high) {
    return low + (high - low) * (static_cast<double>(random() >> 11u) / 9007199254740992.0);
}
double Magnitude(Random &random, double low, double high) {
    return low * std::pow(high / low, Between(random, 0.0, 1.0));
}
Vector Within(Random &random, double x, double y, double z) {
    return Vector{Between(random, -x, x), Between(random, -y, y), Between(random, -z, z)};
}
Vector Direction(Random &random) { return Unit(Within(random, 1.0, 1.0, 1.0)); }

GmMat3 Turn(Random &random, double tilt) {
    Vector axis = Within(random, tilt, 1.0, tilt);
    double w = Between(random, -1.0, 1.0);
    const double length = std::sqrt(Dot(axis, axis) + w * w) + 1e-30;
    axis = axis * (1.0 / length);
    w /= length;
    const auto turned = [&](const Vector &a) {
        const Vector across = Cross(axis, a) * 2.0;
        return ToGame(a + across * w + Cross(axis, across));
    };
    GmMat3 turn;
    turn.basisX = turned({1.0, 0.0, 0.0});
    turn.basisY = turned({0.0, 1.0, 0.0});
    turn.basisZ = turned({0.0, 0.0, 1.0});
    return turn;
}

Vector Placed(const GmIso4 &place, const Vector &a) {
    return FromGame(place.rotation.basisX) * a.x + FromGame(place.rotation.basisY) * a.y +
           FromGame(place.rotation.basisZ) * a.z + FromGame(place.translation);
}

using Triangle = std::array<Vector, 3u>;

// The point of the triangle that is nearest to the origin.
Vector Nearest(const Triangle &triangle) {
    const Vector normal = Cross(triangle[1] - triangle[0], triangle[2] - triangle[0]);
    const double area = Dot(normal, normal);
    if (area > 0.0) {
        const Vector foot = normal * (Dot(triangle[0], normal) / area);
        bool inside = true;
        for (std::size_t corner = 0u; corner < 3u; ++corner) {
            const Vector &start = triangle[corner];
            inside = inside && Dot(Cross(triangle[(corner + 1u) % 3u] - start, foot - start),
                                   normal) >= 0.0;
        }
        if (inside) {
            return foot;
        }
    }
    Vector nearest = triangle[0];
    for (std::size_t corner = 0u; corner < 3u; ++corner) {
        const Vector &start = triangle[corner];
        const Vector along = triangle[(corner + 1u) % 3u] - start;
        const double squared = Dot(along, along);
        const double part =
                squared > 0.0 ? std::clamp(-Dot(start, along) / squared, 0.0, 1.0) : 0.0;
        const Vector point = start + along * part;
        if (Dot(point, point) < Dot(nearest, nearest)) {
            nearest = point;
        }
    }
    return nearest;
}

struct Mesh {
    GmSurfMesh source;
    OptimizedCpuStaticMeshTriangleSidecar sidecar;
    OptimizedCpuCertifiedStaticMeshPacket packet;
    // In the world, by the triangle's cell.
    std::vector<Triangle> triangles;
    std::vector<bool> isTriangle;
};

bool MakeMesh(Random &random, const Vector &middle, Mesh &mesh) {
    std::vector<GmVec3> vertices;
    std::vector<GmSurfMeshTriangle> triangles;
    const Vector origin = Within(random, 32.0, 8.0, 32.0);
    const unsigned kind = static_cast<unsigned>(random() % 5u);
    for (unsigned number = 0u; number < 24u; ++number) {
        const Vector first = origin + Within(random, 4.0, 1.0, 4.0);
        double length = Magnitude(random, 0.05, 40.0);
        double width = Magnitude(random, 0.05, 40.0);
        if (kind == 1u) {
            width = Magnitude(random, 1e-6, 0.1);
        } else if (kind == 2u) {
            length = Magnitude(random, 1e-4, 0.1);
            width = Magnitude(random, 1e-4, 0.1);
        } else if (kind == 3u) {
            length = Magnitude(random, 40.0, 2000.0);
            width = Magnitude(random, 40.0, 2000.0);
        }
        const u32 index = static_cast<u32>(vertices.size());
        vertices.push_back(ToGame(first));
        vertices.push_back(ToGame(first + Direction(random) * length));
        vertices.push_back(ToGame(first + Direction(random) * width));
        GmSurfMeshTriangle triangle;
        triangle.vertexIndex = {index, index + 1u, index + 2u};
        triangle.material = GmLocalMaterialIndex::FromIndex(0u);
        triangles.push_back(triangle);
    }
    if (!mesh.source.SetGeometry(std::move(vertices), std::move(triangles)) ||
        !mesh.sidecar.TryBuild(mesh.source)) {
        return false;
    }
    GmIso4 place;
    place.rotation = Turn(random, random() % 2u == 0u ? 0.0 : 1.0);
    place.translation = {0.0f, 0.0f, 0.0f};
    place.translation = ToGame(middle - Placed(place, origin));
    GmIso4 inverse;
    inverse.SetInverse(place);
    OptimizedCpuStaticMeshTriangleHierarchyView hierarchy;
    if (!mesh.sidecar.TriangleHierarchyView(&hierarchy)) {
        return false;
    }
    mesh.packet = {&mesh.source, place, inverse, &mesh.sidecar, hierarchy,
                   OptimizedCpuMeshTurnOf(place, inverse)};
    const u32 cells = mesh.source.OctreeCellCount();
    mesh.triangles.resize(cells);
    mesh.isTriangle.resize(cells);
    for (u32 cell = 0u; cell < cells; ++cell) {
        mesh.isTriangle[cell] = mesh.source.OctreeCell(cell).ContainsTriangle();
        if (mesh.isTriangle[cell]) {
            const GmSurfMeshTriangle &source =
                    mesh.source.Triangle(mesh.source.OctreeCell(cell).TriangleIndex());
            for (std::size_t corner = 0u; corner < 3u; ++corner) {
                mesh.triangles[cell][corner] =
                        Placed(place, FromGame(mesh.source.Vertex(source.vertexIndex[corner])));
            }
        }
    }
    return true;
}

struct Totals {
    std::uint64_t touching = 0u;
    std::uint64_t found = 0u;
    std::uint64_t lost = 0u;
};

bool RunScene(std::uint64_t seed, Totals &totals) {
    Random random(seed);
    const double range = random() % 4u == 0u ? 8000.0 : 1024.0;
    const Vector middle{Between(random, -range, range), Between(random, 0.0, 300.0),
                        Between(random, -range, range)};
    Mesh mesh;
    if (!MakeMesh(random, middle, mesh)) {
        std::cerr << "seed " << seed << ": no mesh\n";
        return false;
    }
    std::vector<u32> cells;
    for (u32 cell = 0u; cell < mesh.isTriangle.size(); ++cell) {
        if (mesh.isTriangle[cell]) {
            cells.push_back(cell);
        }
    }
    std::vector<OptimizedCpuPacketTriangle> contacts;
    std::vector<std::uint32_t> foundLanes(mesh.isTriangle.size());
    for (unsigned number = 0u; number < 200u; ++number) {
        alignas(32) OptimizedCpuPreparedEllipsoidMeshPacket prepared;
        std::array<GmIso4, 8u> places;
        std::array<Vector, 8u> radii;
        // One lane touches, the others hang where a car's would.
        const std::size_t touching = static_cast<std::size_t>(random() % 8u);
        for (std::size_t offset = 0u; offset < 8u; ++offset) {
            const std::size_t lane = (touching + offset) % 8u;
            const bool isFlat = random() % 8u == 0u;
            radii[lane] = {Magnitude(random, isFlat ? 0.02 : 0.15, 1.0),
                           Magnitude(random, 0.15, 1.0), Magnitude(random, 0.15, 2.5)};
            const GmVec3 size = ToGame(radii[lane]);
            radii[lane] = FromGame(size);
            places[lane].rotation = Turn(random, random() % 2u == 0u ? 0.05 : 1.0);
            // Where the lane rests against a plane in that direction.
            const auto rest = [&](const Vector &normal) {
                const GmMat3 &turn = places[lane].rotation;
                const Vector axes[3u] = {FromGame(turn.basisX) * radii[lane].x,
                                         FromGame(turn.basisY) * radii[lane].y,
                                         FromGame(turn.basisZ) * radii[lane].z};
                const Vector along{Dot(axes[0], normal), Dot(axes[1], normal),
                                   Dot(axes[2], normal)};
                const double length = std::sqrt(Dot(along, along));
                return (axes[0] * along.x + axes[1] * along.y + axes[2] * along.z) *
                       (length > 0.0 ? 1.0 / length : 0.0);
            };
            Vector center;
            if (offset == 0u || random() % 2u == 0u) {
                Triangle triangle = mesh.triangles[cells[random() % cells.size()]];
                std::rotate(triangle.begin(),
                            triangle.begin() + static_cast<std::ptrdiff_t>(random() % 3u),
                            triangle.end());
                const Vector side = triangle[1] - triangle[0];
                const Vector normal = Unit(Cross(side, triangle[2] - triangle[0]));
                const Vector outward = Unit(Cross(Unit(side), normal));
                const double first = Between(random, 0.0, 1.0);
                const unsigned kind = static_cast<unsigned>(random() % 3u);
                Vector direction = normal;
                Vector point = triangle[0] + side * first;
                if (kind == 0u) {
                    point = point + (triangle[2] - triangle[0]) *
                                            Between(random, 0.0, 1.0 - first);
                } else {
                    if (kind == 2u) {
                        point = triangle[0];
                        direction = direction + Unit(side) * Between(random, -1.0, 0.0);
                    }
                    direction = Unit(direction * Between(random, 0.0, 1.0) +
                                     outward * Between(random, 0.0, 1.0));
                }
                const Vector way = rest(direction);
                center = point + way * (1.0 - Magnitude(random, 1e-8, 1e-2));
            } else {
                center = FromGame(places[touching].translation) +
                         Within(random, 1.5, 0.5, 2.0);
            }
            places[lane].translation = ToGame(center);
            const GmMat3 &turn = places[lane].rotation;
            prepared.SetRadii(lane, size);
            prepared.worldXx.values[lane] = turn.basisX.x;
            prepared.worldYx.values[lane] = turn.basisX.y;
            prepared.worldZx.values[lane] = turn.basisX.z;
            prepared.worldXy.values[lane] = turn.basisY.x;
            prepared.worldYy.values[lane] = turn.basisY.y;
            prepared.worldZy.values[lane] = turn.basisY.z;
            prepared.worldXz.values[lane] = turn.basisZ.x;
            prepared.worldYz.values[lane] = turn.basisZ.y;
            prepared.worldZz.values[lane] = turn.basisZ.z;
            prepared.worldTx.values[lane] = places[lane].translation.x;
            prepared.worldTy.values[lane] = places[lane].translation.y;
            prepared.worldTz.values[lane] = places[lane].translation.z;
        }
        OptimizedCpuNearLanes lanes;
        if (!PrepareOptimizedCpuNearLanes(prepared, &lanes)) {
            std::cerr << "seed " << seed << ": the search does not take the lanes\n";
            return false;
        }
        // The region, at times just the car's own box.
        const auto room = [&] {
            return static_cast<float>(random() % 4u == 0u ? 0.0 : Magnitude(random, 0.01, 24.0));
        };
        GmVec3 low = lanes.minimumOfAll;
        GmVec3 high = lanes.maximumOfAll;
        low = {low.x - room(), low.y - room(), low.z - room()};
        high = {high.x + room(), high.y + room(), high.z + room()};
        const OptimizedCpuNearMargins margins =
                OptimizedCpuNearMarginsFor(mesh.packet.meshIso, low, high);
        if (margins.mesh == 0.0f) {
            continue;
        }
        OptimizedCpuNearTriangleSet set;
        set.Reset(low, high);
        std::vector<u32> numbers(mesh.packet.triangles->NearTriangleCount());
        std::iota(numbers.begin(), numbers.end(), 0u);
        set.AddTriangles(0u, mesh.packet.meshIso,
                         mesh.packet.triangles->NearTriangles(), numbers.data(),
                         numbers.size(), margins);
        contacts.resize(set.Size() + 1u);
        const std::size_t count =
                FindOptimizedCpuNearContacts(set, prepared, lanes, contacts.data());
        std::fill(foundLanes.begin(), foundLanes.end(), 0u);
        for (std::size_t index = 0u; index < count; ++index) {
            foundLanes[contacts[index].cellIndex] = contacts[index].laneMask;
        }
        for (const u32 cell : cells) {
            const Triangle &triangle = mesh.triangles[cell];
            const Vector normal =
                    Cross(triangle[1] - triangle[0], triangle[2] - triangle[0]);
            for (std::size_t lane = 0u; lane < 8u; ++lane) {
                const bool isFound = (foundLanes[cell] >> lane & 1u) != 0u;
                totals.found += isFound ? 1u : 0u;
                const Vector center = FromGame(places[lane].translation);
                if (Dot(center - triangle[0], normal) < 0.0) {
                    continue;
                }
                const GmMat3 &turn = places[lane].rotation;
                Triangle unit;
                for (std::size_t corner = 0u; corner < 3u; ++corner) {
                    const Vector way = triangle[corner] - center;
                    unit[corner] = {Dot(way, FromGame(turn.basisX)) / radii[lane].x,
                                    Dot(way, FromGame(turn.basisY)) / radii[lane].y,
                                    Dot(way, FromGame(turn.basisZ)) / radii[lane].z};
                }
                const Vector nearest = Nearest(unit);
                if (Dot(nearest, nearest) > 1.0) {
                    continue;
                }
                ++totals.touching;
                if (!isFound && ++totals.lost <= 20u) {
                    std::cerr << "seed " << seed << " place " << number << " lane " << lane
                              << " cell " << cell << ": touches at "
                              << std::sqrt(Dot(nearest, nearest)) << " and is not found\n";
                }
            }
        }
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    std::uint64_t first = 1u;
    std::uint64_t scenes = 400u;
    if (argc == 3) {
        first = std::strtoull(argv[1], nullptr, 10);
        scenes = std::strtoull(argv[2], nullptr, 10);
    }
    const tmnf::simulation::DeterministicExecutionScope scope;
    if (!scope.Established()) {
        std::cerr << "the floating-point environment could not be set\n";
        return 1;
    }
    Totals totals;
    bool complete = true;
    for (std::uint64_t seed = first; seed < first + scenes; ++seed) {
        complete = RunScene(seed, totals) && complete;
    }
    std::cout << totals.touching << " touching pairs, " << totals.found << " found, "
              << totals.lost << " touching ones lost\n";
    return complete && totals.lost == 0u && totals.touching != 0u ? 0 : 1;
}
