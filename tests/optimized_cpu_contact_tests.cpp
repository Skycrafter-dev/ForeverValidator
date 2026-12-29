// The optimized CPU engine finds the same contacts as the reference, bit for bit.
//
// Every seed makes a scene of a few meshes and puts a car in many places, most
// of them where a shape only just touches a face, an edge or a corner. That is
// where a search that leaves out one test too many, or one too few, shows. From
// some of them it drives on in small steps, for what the engine keeps from one
// step to the next.
//
//   (no arguments)       scenes that failed once, then some with new seeds
//   FIRST_SEED SCENES    that many scenes from there
//
// Every eighth new seed also makes a scene of triangles hardly larger than
// points, with normals of their own as an archived mesh has them. A sphere
// touches the plane of one from wherever its box meets the triangle's, far
// from the sphere itself.
//
// Another eighth makes a scene around the origin, from a few round numbers,
// quarter turns and zeros of both signs, so that places and normals of contacts
// are zeros, too, whose signs count. Some of its triangles have a side about as
// short as the collision and the search still measure, and its shapes stand
// right above the sides or just outside of the short ones.
//
// Every second seed also drives a car with speeds of its own through ticks of a
// few passes, as a race does, among bodies that move from tick to tick. The
// boxes of the car's tree are spoilt before each pass, so that contacts differ
// if the engine reads them without making them first.
//
// Every seed also makes lists of contacts that are like each other and asks for
// the order of the response.
//
// FOREVERVALIDATOR_CPU chooses the instruction set, once for a process.

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <utility>
#include <vector>

#include "engine/core/gm_types.h"
#include "engine/physics/collision/hms_collision.h"
#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/physics/dynamics/hms_dyna.h"
#include "engine/physics/dynamics/hms_item.h"
#include "engine/physics/geometry/gm_surface.h"
#include "engine/physics/geometry/plug_surface.h"
#include "engine/rendering/plug_tree.h"
#include "engine/scene/plug_solid.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_car_tick.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_contact_order.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_surface_transform_cache.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_collision_bounds_plan.h"
#include "simulation/runtime/replay_deterministic_execution.h"

namespace {

using Zone = CHmsCollisionManager::SZone;

constexpr int PlacesPerScene = 200;

enum class Triangles { Any, Points, Round };

// Scenes in which the two engines once differed.
constexpr std::uint64_t KnownSeeds[] = {
        10000011u, 10000042u, 10000069u, 10000689u, 10000698u, 10000933u,
        10001799u, 10002346u, 10002462u, 10003113u, 10007689u, 10013035u,
        40000002u, 40000005u, 40000147u, 40000705u,
};
// Scenes of points that show whether the search looks far enough for them.
constexpr std::uint64_t PointSeeds[] = {433u, 465u, 100408u, 777136u};
// Scenes of round numbers that show the signs of zeros and short sides.
constexpr std::uint64_t RoundSeeds[] = {172u, 516u, 1324u, 1372u};

// The same numbers with every compiler: only operations that IEEE 754 defines,
// and one draw for each full expression or element of a braced list.
class Random {
public:
    explicit Random(std::uint64_t seed) : state_(seed * 0x2545f4914f6cdd1dull) {}

    std::uint64_t Next() {
        std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31u);
    }
    std::uint32_t Below(std::uint32_t count) {
        return static_cast<std::uint32_t>(((Next() >> 32u) * count) >> 32u);
    }
    bool OneIn(std::uint32_t count) { return Below(count) == 0u; }
    double Between(double low, double high) {
        const double part = static_cast<double>(Next() >> 11u) / 9007199254740992.0;
        return low + (high - low) * part;
    }
    // Each power of two between the two is as likely as the others.
    double Magnitude(double low, double high) {
        std::uint32_t powers = 0u;
        for (double at = low; at < high; at *= 2.0) {
            ++powers;
        }
        double value = low;
        for (std::uint32_t power = Below(powers); power > 0u; --power) {
            value *= 2.0;
        }
        return std::min(high, value * Between(1.0, 2.0));
    }
    double SignedMagnitude(double low, double high) {
        const double value = Magnitude(low, high);
        return OneIn(2u) ? -value : value;
    }

private:
    std::uint64_t state_;
};

struct Vector {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

Vector operator+(const Vector &a, const Vector &b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
Vector operator-(const Vector &a, const Vector &b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
Vector operator*(const Vector &a, double factor) {
    return {a.x * factor, a.y * factor, a.z * factor};
}
double Dot(const Vector &a, const Vector &b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
Vector Cross(const Vector &a, const Vector &b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
Vector Unit(const Vector &a) {
    const double length = std::sqrt(Dot(a, a));
    return length > 0.0 ? a * (1.0 / length) : Vector{0.0, 1.0, 0.0};
}
Vector FromGame(const GmVec3 &a) {
    return {a.x, a.y, a.z};
}
GmVec3 ToGame(const Vector &a) {
    return {static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(a.z)};
}
Vector Turned(const GmMat3 &turn, const Vector &a) {
    return FromGame(turn.basisX) * a.x + FromGame(turn.basisY) * a.y +
           FromGame(turn.basisZ) * a.z;
}

Vector RandomVector(Random &random, double x, double y, double z) {
    return Vector{random.Between(-x, x), random.Between(-y, y), random.Between(-z, z)};
}
Vector RandomDirection(Random &random) {
    return Unit(RandomVector(random, 1.0, 1.0, 1.0));
}

enum class Turn { None, Quarter, Level, Any };

GmMat3 RandomTurn(Random &random, Turn kind) {
    GmMat3 turn;
    turn.basisX = {1.0f, 0.0f, 0.0f};
    turn.basisY = {0.0f, 1.0f, 0.0f};
    turn.basisZ = {0.0f, 0.0f, 1.0f};
    if (kind == Turn::Quarter) {
        constexpr float Cosines[4] = {1.0f, 0.0f, -1.0f, 0.0f};
        const std::uint32_t quarter = random.Below(4u);
        const float cosine = Cosines[quarter];
        const float sine = Cosines[(quarter + 3u) % 4u];
        turn.basisX = {cosine, 0.0f, sine};
        turn.basisZ = {-sine, 0.0f, cosine};
    } else if (kind != Turn::None) {
        // From a quaternion, which needs no sine or cosine.
        const double tilt = kind == Turn::Any ? 1.0 : 0.0;
        Vector axis = RandomVector(random, tilt, 1.0, tilt);
        double w = random.Between(-1.0, 1.0);
        const double length = std::sqrt(Dot(axis, axis) + w * w) + 1e-30;
        axis = axis * (1.0 / length);
        w /= length;
        const auto turned = [&](const Vector &a) {
            const Vector across = Cross(axis, a) * 2.0;
            return ToGame(a + across * w + Cross(axis, across));
        };
        turn.basisX = turned({1.0, 0.0, 0.0});
        turn.basisY = turned({0.0, 1.0, 0.0});
        turn.basisZ = turned({0.0, 0.0, 1.0});
    }
    return turn;
}
// Each zero with a sign of its own.
void SignZeros(Random &random, GmVec3 &value) {
    for (float GmVec3::*axis : {&GmVec3::x, &GmVec3::y, &GmVec3::z}) {
        if (value.*axis == 0.0f) {
            value.*axis = random.OneIn(2u) ? -0.0f : 0.0f;
        }
    }
}
// Upside down or not, along the axes.
GmMat3 RoundTurn(Random &random) {
    GmMat3 turn = RandomTurn(random, Turn::Quarter);
    if (random.OneIn(4u)) {
        turn.basisX = ToGame(FromGame(turn.basisX) * -1.0);
        turn.basisY = ToGame(FromGame(turn.basisY) * -1.0);
    }
    SignZeros(random, turn.basisX);
    SignZeros(random, turn.basisY);
    SignZeros(random, turn.basisZ);
    return turn;
}
Turn RandomTurnKind(Random &random) {
    constexpr Turn Kinds[] = {
            Turn::None, Turn::Quarter, Turn::Quarter, Turn::Level, Turn::Any};
    return Kinds[random.Below(5u)];
}

void MoveByUlps(float &value, int count) {
    const float end = count < 0 ? -std::numeric_limits<float>::infinity()
                                : std::numeric_limits<float>::infinity();
    for (int step = std::abs(count); step > 0; --step) {
        value = std::nextafter(value, end);
    }
}

CPlugMaterial &Material(std::size_t index) {
    static const std::array<CMwNodRef<CPlugMaterial>, 4u> materials = [] {
        std::array<CMwNodRef<CPlugMaterial>, 4u> made;
        for (std::size_t number = 0u; number < made.size(); ++number) {
            made[number] = CMwNodRef<CPlugMaterial>(new CPlugMaterial());
            made[number]->SetSurfaceMaterialId(
                    static_cast<EPlugSurfaceMaterialId>(number + 1u));
        }
        return made;
    }();
    return *materials[index % materials.size()];
}

struct Body {
    CMwNodRef<CPlugSolid> solid;
    CMwNodRef<CHmsItem> item;
    CHmsCorpus corpus;

    void Take(std::unique_ptr<CPlugTree> tree, CHmsItem::ECollisionGroup group) {
        tree->SetCollisionEnabled(true);
        solid = CMwNodRef<CPlugSolid>(new CPlugSolid());
        solid->SetOwnedTree(std::move(tree), 0);
        solid->CollisionTree()->UpdateBoundingBox(0);
        item = CMwNodRef<CHmsItem>(new CHmsItem());
        item->SetCollisionGroup(group);
        item->SetIsCollisionStatic(group == CHmsItem::ECollisionGroup_Static);
        item->SetSolid(solid);
        corpus.SetItem(item);
    }
};

// ---- The car -----------------------------------------------------------------

struct Shape {
    CPlugTree *tree = nullptr;
    CPlugTree *around = nullptr;
    Vector radii;

    GmIso4 LocationIn(const GmIso4 &car) const {
        GmIso4 location = tree->LocalIso();
        if (around != nullptr) {
            location.Mult(around->LocalIso());
        }
        location.Mult(car);
        return location;
    }
};

struct Car {
    std::vector<Shape> shapes;
    Body body;
};

void PlaceShape(Random &random, CPlugTree &tree, Turn turn, const Vector &middle) {
    GmIso4 location;
    location.rotation = RandomTurn(random, turn);
    location.translation = ToGame(middle + RandomVector(random, 0.1, 0.1, 0.1));
    tree.SetUseLocation(1);
    tree.SetLocation(location);
}

// What Stadium's own car has besides: its body's ellipsoids are all turned the
// same way, a little about the x axis, its wheels not at all, and none is very
// flat.
void MakeOwnShapes(Random &random, std::vector<Shape> &shapes) {
    // The sine and the cosine of twice the angle whose tangent this is.
    const double half = random.Between(-0.1, 0.1);
    const double sine = 2.0 * half / (1.0 + half * half);
    const double cosine = (1.0 - half * half) / (1.0 + half * half);
    for (std::size_t number = 0u; number < shapes.size(); ++number) {
        CPlugTree &tree = *shapes[number].tree;
        GmIso4 location = tree.LocalIso();
        location.rotation = RandomTurn(random, Turn::None);
        if (number >= 4u) {
            location.rotation.basisY = ToGame({0.0, cosine, sine});
            location.rotation.basisZ = ToGame({0.0, -sine, cosine});
            const Vector radii = {random.Between(0.3, 0.6),
                                  random.Between(0.3, 0.5),
                                  random.Between(0.4, 2.0)};
            shapes[number].radii = radii;
            CPlugSurfaceGeom &geometry = *tree.Surface()->GeometryNode();
            auto made = std::make_unique<GmSurfEllipsoid>();
            made->radii = ToGame(radii);
            made->material = geometry.Surface()->material;
            geometry.SetGmSurf(std::move(made));
            geometry.ComputeBoundingBox();
        }
        tree.SetLocation(location);
    }
}

// Stadium's kind of car, eight ellipsoids side by side, or up to nine
// ellipsoids and spheres, some of them within others, as the other cars have:
// all of those within the first with one body.
void MakeCar(Random &random, bool stadium, Car &car, bool oneBody = false, bool own = false) {
    auto root = std::make_unique<CPlugTree>();
    const std::uint32_t count = stadium ? 8u : 1u + random.Below(9u);
    for (std::uint32_t number = 0u; number < count; ++number) {
        const bool sphere = !stadium && random.OneIn(2u);
        const bool wheel = stadium && number < 4u;
        Shape shape;
        std::unique_ptr<GmSurf> geometry;
        if (sphere) {
            auto made = std::make_unique<GmSurfSphere>();
            made->radius = static_cast<float>(random.Magnitude(0.05, 3.0));
            shape.radii = {made->radius, made->radius, made->radius};
            geometry = std::move(made);
        } else {
            auto made = std::make_unique<GmSurfEllipsoid>();
            made->radii = wheel ? GmVec3{0.182f, 0.364f, 0.364f}
                                : ToGame(Vector{random.Magnitude(0.1, 1.5),
                                                random.Magnitude(0.1, 1.5),
                                                random.Magnitude(0.1, 3.0)});
            shape.radii = FromGame(made->radii);
            geometry = std::move(made);
        }
        CMwNodRef<CPlugSurfaceGeom> geom(new CPlugSurfaceGeom());
        geom->SetGmSurf(std::move(geometry));
        geom->ComputeBoundingBox();
        CMwNodRef<CPlugSurface> surface(new CPlugSurface());
        surface->SetGeometry(geom);
        surface->AttachSingleMaterial(Material(number));

        auto tree = std::make_unique<CPlugTree>();
        shape.tree = tree.get();
        tree->SetSurface(surface);
        tree->SetCollisionEnabled(true);
        const Vector middle =
                wheel ? Vector{number % 2u != 0u ? 0.86 : -0.86, 0.35, number < 2u ? 1.78 : -1.21}
                      : RandomVector(random, 1.0, 0.5, 1.8);
        PlaceShape(random, *tree, stadium ? Turn::Level : RandomTurnKind(random), middle);

        if (!stadium && number > 0u && random.OneIn(3u)) {
            const Shape &other = car.shapes[oneBody ? 0u : random.Below(number)];
            if (other.around == nullptr) {
                shape.around = other.tree;
            }
        }
        (shape.around != nullptr ? shape.around : root.get())->AddOwnedChild(std::move(tree));
        car.shapes.push_back(shape);
    }
    if (stadium && own) {
        MakeOwnShapes(random, car.shapes);
    }
    car.body.Take(std::move(root), CHmsItem::ECollisionGroup_Dynamic);
}

// The scenes of these seeds have it if their car is of Stadium's kind.
bool HasOwnCar(std::uint64_t seed) { return seed % 3u == 0u; }

// Stadium's kind of car once more, all of round numbers.
void MakeRoundCar(Random &random, Car &car) {
    auto root = std::make_unique<CPlugTree>();
    for (std::uint32_t number = 0u; number < 8u; ++number) {
        const auto radius = [&] { return static_cast<float>(1u << random.Below(3u)) * 0.25f; };
        auto geometry = std::make_unique<GmSurfEllipsoid>();
        geometry->radii.x = radius();
        geometry->radii.y = radius();
        geometry->radii.z = radius();
        Shape shape;
        shape.radii = FromGame(geometry->radii);
        CMwNodRef<CPlugSurfaceGeom> geom(new CPlugSurfaceGeom());
        geom->SetGmSurf(std::move(geometry));
        CMwNodRef<CPlugSurface> surface(new CPlugSurface());
        surface->SetGeometry(geom);
        surface->AttachSingleMaterial(Material(number));
        auto tree = std::make_unique<CPlugTree>();
        shape.tree = tree.get();
        tree->SetSurface(surface);
        tree->SetCollisionEnabled(true);
        GmIso4 location;
        location.rotation = RoundTurn(random);
        location.translation = {static_cast<float>(random.Below(5u)) * 0.5f - 1.0f, 0.0f,
                                static_cast<float>(random.Below(5u)) * 0.5f - 1.0f};
        SignZeros(random, location.translation);
        tree->SetUseLocation(1);
        tree->SetLocation(location);
        root->AddOwnedChild(std::move(tree));
        car.shapes.push_back(shape);
    }
    car.body.Take(std::move(root), CHmsItem::ECollisionGroup_Dynamic);
}

// ---- The map -----------------------------------------------------------------

using Triangle = std::array<Vector, 3u>;

struct Map {
    std::vector<Triangle> triangles;
    // How the mesh of each of them is turned.
    std::vector<GmMat3> turns;
    Body body;
};

std::vector<Triangle> RandomTriangles(Random &random) {
    std::vector<Triangle> triangles;
    const Vector middle = RandomVector(random, 16.0, 4.0, 16.0);
    const std::uint32_t kind = random.Below(8u);
    if (kind < 3u) {
        // A floor, flat or not.
        constexpr int Side = 6;
        const double step = random.Magnitude(0.5, 16.0);
        const double height = random.OneIn(2u) ? random.Between(0.0, 0.3) * step : 0.0;
        std::vector<Vector> points;
        for (int x = 0; x <= Side; ++x) {
            for (int z = 0; z <= Side; ++z) {
                points.push_back(middle + Vector{(x - Side / 2) * step,
                                                 random.Between(-height, height),
                                                 (z - Side / 2) * step});
            }
        }
        for (std::size_t x = 0u; x < Side; ++x) {
            for (std::size_t z = 0u; z < Side; ++z) {
                const std::size_t at = x * (Side + 1u) + z;
                triangles.push_back({points[at], points[at + 1u], points[at + Side + 1u]});
                triangles.push_back(
                        {points[at + 1u], points[at + Side + 2u], points[at + Side + 1u]});
            }
        }
        return triangles;
    }
    for (int number = 0; number < 24; ++number) {
        const Vector first = middle + RandomVector(random, 3.0, 1.0, 3.0);
        const Vector along = RandomDirection(random);
        const Vector aside = RandomDirection(random);
        double length = random.Magnitude(0.05, 40.0);
        double width = random.Magnitude(0.05, 40.0);
        double share = 0.0;
        if (kind == 3u) {
            // Needles.
            length = random.Magnitude(0.1, 300.0);
            width = random.Magnitude(1e-7, 0.1);
            share = random.Between(0.0, 1.0);
        } else if (kind == 4u) {
            // One short side, at any corner.
            width = random.Magnitude(1e-7, 1e-2);
        } else if (kind == 5u) {
            length = random.Magnitude(1e-6, 3e-2);
            width = random.Magnitude(1e-6, 3e-2);
        } else if (kind == 6u) {
            length = random.Magnitude(100.0, 6000.0);
            width = random.Magnitude(100.0, 6000.0);
        }
        Triangle triangle{first, first + along * length,
                          first + along * (length * share) + aside * width};
        std::rotate(triangle.begin(), triangle.begin() + random.Below(3u), triangle.end());
        triangles.push_back(triangle);
    }
    return triangles;
}

std::vector<Triangle> RandomPoints(Random &random) {
    std::vector<Triangle> triangles;
    const Vector middle = RandomVector(random, 16.0, 4.0, 16.0);
    for (int number = 0; number < 24; ++number) {
        const Vector first = middle + RandomVector(random, 3.0, 1.0, 3.0);
        Triangle triangle{first, first, first};
        for (std::size_t corner = 1u; corner < 3u; ++corner) {
            const double length = random.Magnitude(1e-9, 1e-4);
            triangle[corner] = first + RandomDirection(random) * length;
        }
        triangles.push_back(triangle);
    }
    return triangles;
}

// In the plane of the floor, some of them with a very short side.
std::vector<Triangle> RoundTriangles(Random &random) {
    std::vector<Triangle> triangles;
    const auto at = [&](std::uint32_t steps, double step) {
        return (static_cast<double>(random.Below(2u * steps + 1u)) - steps) * step;
    };
    for (int number = 0; number < 12; ++number) {
        Vector first;
        first.x = at(4u, 0.25);
        first.z = at(4u, 0.25);
        Vector along;
        along.x = at(2u, 1.0);
        along.z = at(2u, 1.0);
        if (along.x == 0.0 && along.z == 0.0) {
            along.x = 1.0;
        }
        const Vector aside{-along.z, 0.0, along.x};
        double width = random.OneIn(2u) ? 1.0 : -1.0;
        double share = at(2u, 0.5);
        if (random.OneIn(2u)) {
            width *= random.Magnitude(1e-7, 1e-4);
            share = 0.0;
        }
        triangles.push_back({first, first + along, first + along * share + aside * width});
    }
    return triangles;
}

// Boxes that are off by as much as the loader of archived ones takes, or more
// levels than the packets that walk a mesh have room for.
bool ChangeTree(Random &random, GmSurfMesh &mesh, bool deep, Triangles kind) {
    std::vector<GmVec3> vertices;
    std::vector<GmSurfMeshTriangle> triangles;
    std::vector<GmMeshOctreeCell> cells;
    for (u32 index = 0u; index < mesh.VertexCount(); ++index) {
        vertices.push_back(mesh.Vertex(index));
    }
    for (u32 index = 0u; index < mesh.TriangleCount(); ++index) {
        triangles.push_back(mesh.Triangle(index));
        if (kind == Triangles::Points) {
            triangles.back().normal = ToGame(RandomDirection(random));
        }
    }
    const u32 count = mesh.OctreeCellCount();
    const u32 levels = deep ? 1u + random.Below(60u) : 0u;
    for (u32 level = 0u; level < levels; ++level) {
        GmMeshOctreeCell cell = GmMeshOctreeCell::Branch(mesh.OctreeCell(0u).Bounds());
        cell.SetSubtreeEntryCount(count + levels - level);
        cells.push_back(cell);
    }
    for (u32 index = 0u; index < count; ++index) {
        GmMeshOctreeCell cell = mesh.OctreeCell(index);
        if (!deep) {
            GmBoxAligned box = cell.Bounds();
            box.center = ToGame(FromGame(box.center) + RandomVector(random, 2.4e-4, 2.4e-4, 2.4e-4));
            const Vector half =
                    FromGame(box.halfExtents) + RandomVector(random, 2.4e-4, 2.4e-4, 2.4e-4);
            box.halfExtents = ToGame({std::max(0.0, half.x), std::max(0.0, half.y), std::max(0.0, half.z)});
            cell.SetBounds(box);
        }
        cells.push_back(cell);
    }
    return mesh.SetGeometry(std::move(vertices), std::move(triangles), std::move(cells),
                            GmSurfMesh::PlaneSource::Archived);
}

std::unique_ptr<GmSurfMesh> MakeMesh(Random &random, std::uint32_t treeKind, Triangles kind) {
    std::vector<GmVec3> vertices;
    std::vector<GmSurfMeshTriangle> triangles;
    for (const Triangle &source :
         kind == Triangles::Points  ? RandomPoints(random)
         : kind == Triangles::Round ? RoundTriangles(random)
                                    : RandomTriangles(random)) {
        const u32 first = static_cast<u32>(vertices.size());
        for (const Vector &vertex : source) {
            vertices.push_back(ToGame(vertex));
        }
        GmSurfMeshTriangle triangle;
        triangle.vertexIndex = {first, first + 1u, first + 2u};
        if (random.OneIn(2u)) {
            std::swap(triangle.vertexIndex[1], triangle.vertexIndex[2]);
        }
        triangle.material = GmLocalMaterialIndex::FromIndex(
                static_cast<std::uint16_t>(random.Below(4u)));
        triangles.push_back(triangle);
    }
    auto mesh = std::make_unique<GmSurfMesh>();
    if (!mesh->SetGeometry(std::move(vertices), std::move(triangles))) {
        return nullptr;
    }
    if (treeKind < 3u) {
        if (!ChangeTree(random, *mesh, treeKind == 2u, kind)) {
            return nullptr;
        }
    } else if (treeKind == 3u) {
        // TMUnlimiter's scaled blocks.
        return mesh->CloneScaled(ToGame(Vector{random.Magnitude(0.2, 5.0),
                                               random.Magnitude(0.2, 5.0),
                                               random.Magnitude(0.2, 5.0)}));
    }
    return mesh;
}

// Several copies stand for blocks in the same place.
void AddMesh(Map &map, CPlugTree &root, std::unique_ptr<GmSurfMesh> mesh, const GmIso4 &location,
             std::uint32_t copies = 1u) {
    for (u32 index = 0u; index < mesh->TriangleCount(); ++index) {
        Triangle triangle;
        for (std::size_t corner = 0u; corner < 3u; ++corner) {
            const GmVec3 &vertex = mesh->Vertex(mesh->Triangle(index).vertexIndex[corner]);
            triangle[corner] = Turned(location.rotation, FromGame(vertex)) +
                               FromGame(location.translation);
        }
        map.triangles.push_back(triangle);
        map.turns.push_back(location.rotation);
    }
    CMwNodRef<CPlugSurfaceGeom> geom(new CPlugSurfaceGeom());
    geom->SetGmSurf(std::move(mesh));
    geom->ComputeBoundingBox();
    CMwNodRef<CPlugSurface> surface(new CPlugSurface());
    surface->SetGeometry(geom);
    surface->SetMaterialCount(4u);
    for (u32 material = 0u; material < 4u; ++material) {
        surface->SetMaterialAt(material, &Material(material));
    }
    for (; copies > 0u; --copies) {
        auto tree = std::make_unique<CPlugTree>();
        tree->SetSurface(surface);
        tree->SetCollisionEnabled(true);
        tree->SetUseLocation(1);
        tree->SetLocation(location);
        root.AddOwnedChild(std::move(tree));
    }
}

void PlaceMap(Random &random, Map &map, std::unique_ptr<CPlugTree> root) {
    map.body.Take(std::move(root), CHmsItem::ECollisionGroup_Static);
    GmIso4 origin;
    origin.rotation = RandomTurn(random, Turn::None);
    origin.translation = {0.0f, 0.0f, 0.0f};
    map.body.corpus.SetLocation(origin);
}

bool MakeRoundMap(Random &random, Map &map) {
    auto root = std::make_unique<CPlugTree>();
    const std::uint32_t count = 1u + random.Below(3u);
    for (std::uint32_t number = 0u; number < count; ++number) {
        std::unique_ptr<GmSurfMesh> mesh = MakeMesh(random, 5u, Triangles::Round);
        if (mesh == nullptr) {
            return false;
        }
        GmIso4 location;
        location.rotation = RoundTurn(random);
        if (random.OneIn(3u)) {
            // A wall.
            std::swap(location.rotation.basisX, location.rotation.basisY);
            std::swap(location.rotation.basisY, location.rotation.basisZ);
        }
        location.translation = {0.0f, 0.0f, 0.0f};
        SignZeros(random, location.translation);
        AddMesh(map, *root, std::move(mesh), location);
    }
    PlaceMap(random, map, std::move(root));
    return true;
}

bool MakeMap(Random &random, Triangles kind, Map &map, std::uint32_t copies = 1u) {
    if (kind == Triangles::Round) {
        return MakeRoundMap(random, map);
    }
    // Most meshes lie where maps do, some as far out as custom maps can go.
    constexpr double Ranges[] = {1024.0, 1024.0, 1024.0, 4096.0, 2e4, 2e5, 5e6, 1e9};
    const double range = Ranges[random.Below(8u)];
    const Vector middle{random.Between(-range, range), random.Between(0.0, std::min(range, 300.0)),
                        random.Between(-range, range)};
    const std::uint32_t treeKind = random.Below(kind == Triangles::Points ? 2u : 6u);
    const Turn turn = RandomTurnKind(random);
    auto root = std::make_unique<CPlugTree>();
    // The reference cannot divide several meshes that far out into boxes.
    const std::uint32_t count = range > 1e6 ? 1u : 1u + random.Below(5u);
    for (std::uint32_t number = 0u; number < count; ++number) {
        std::unique_ptr<GmSurfMesh> mesh = MakeMesh(random, treeKind, kind);
        if (mesh == nullptr) {
            return false;
        }
        GmIso4 location;
        location.rotation = RandomTurn(random, turn);
        if (random.OneIn(10u)) {
            // Mirrored or of another size.
            const double size = random.OneIn(2u) ? -1.0 : random.Magnitude(0.3, 3.0);
            location.rotation.basisX = ToGame(FromGame(location.rotation.basisX) * size);
        }
        location.translation = ToGame(middle + RandomVector(random, 2.0, 1.0, 2.0) -
                                      Turned(location.rotation, FromGame(mesh->Vertex(0u))));
        AddMesh(map, *root, std::move(mesh), location, copies);
    }
    PlaceMap(random, map, std::move(root));
    return true;
}

// ---- Where the car goes ------------------------------------------------------

// A place in which one shape of the car just touches a triangle, or nearly so.
GmIso4 TouchingPlace(Random &random, const Map &map, const Car &car) {
    GmIso4 place;
    place.rotation = RandomTurn(random, RandomTurnKind(random));
    place.translation = {0.0f, 0.0f, 0.0f};
    const Shape &shape = car.shapes[random.Below(static_cast<std::uint32_t>(car.shapes.size()))];
    const GmIso4 within = shape.LocationIn(place);
    const std::array<Vector, 3u> axes = {
            FromGame(within.rotation.basisX) * shape.radii.x,
            FromGame(within.rotation.basisY) * shape.radii.y,
            FromGame(within.rotation.basisZ) * shape.radii.z};
    // How far to move the shape for it to rest on a plane with that normal.
    const auto rest = [&](const Vector &normal) {
        const Vector along{Dot(axes[0], normal), Dot(axes[1], normal), Dot(axes[2], normal)};
        const double length = std::sqrt(Dot(along, along));
        return (axes[0] * along.x + axes[1] * along.y + axes[2] * along.z) *
               (length > 0.0 ? 1.0 / length : 0.0);
    };

    Triangle triangle =
            map.triangles[random.Below(static_cast<std::uint32_t>(map.triangles.size()))];
    std::rotate(triangle.begin(), triangle.begin() + random.Below(3u), triangle.end());
    const Vector side = triangle[1] - triangle[0];
    const Vector normal = Unit(Cross(side, triangle[2] - triangle[0]));
    const Vector outward = Unit(Cross(Unit(side), normal));
    Vector middle;
    const std::uint32_t kind = random.Below(8u);
    if (kind < 3u) {
        const double first = random.Between(0.0, 1.0);
        const double second = random.Between(0.0, 1.0 - first);
        middle = triangle[0] + side * first + (triangle[2] - triangle[0]) * second + rest(normal);
    } else if (kind < 7u) {
        const double part = kind < 6u ? random.Between(0.0, 1.0) : 0.0;
        const Vector away{random.Between(-0.2, 1.0), random.Between(0.0, 1.0),
                          kind < 6u ? 0.0 : random.Between(-1.0, 0.2)};
        middle = triangle[0] + side * part +
                 rest(Unit(outward * away.x + normal * away.y + Unit(side) * away.z));
    } else {
        middle = triangle[0] + RandomVector(random, 3.0, 2.0, 3.0);
    }
    if (random.OneIn(3u)) {
        middle = middle + normal * random.SignedMagnitude(1e-7, 1e-2);
    }
    place.translation = ToGame(middle - FromGame(within.translation));
    for (float GmVec3::*axis : {&GmVec3::x, &GmVec3::y, &GmVec3::z}) {
        MoveByUlps(place.translation.*axis, static_cast<int>(random.Below(7u)) - 3);
    }
    return place;
}

// A shape right above a side of a triangle, or a little outside of a side that
// has hardly a length.
GmIso4 RoundPlace(Random &random, const Map &map, const Car &car) {
    GmIso4 place;
    place.rotation = random.OneIn(4u) ? RandomTurn(random, RandomTurnKind(random)) : RoundTurn(random);
    place.translation = {0.0f, 0.0f, 0.0f};
    const Shape &shape = car.shapes[random.Below(static_cast<std::uint32_t>(car.shapes.size()))];
    const GmIso4 within = shape.LocationIn(place);
    Triangle triangle =
            map.triangles[random.Below(static_cast<std::uint32_t>(map.triangles.size()))];
    const auto sideLength = [&](std::size_t corner) {
        const Vector side = triangle[(corner + 1u) % 3u] - triangle[corner];
        return Dot(side, side);
    };
    const bool outside = random.OneIn(3u);
    std::size_t corner = random.Below(3u);
    if (outside) {
        for (std::size_t other = 0u; other < 3u; ++other) {
            corner = sideLength(other) < sideLength(corner) ? other : corner;
        }
    }
    std::rotate(triangle.begin(), triangle.begin() + static_cast<std::ptrdiff_t>(corner),
                triangle.end());
    const Vector side = triangle[1] - triangle[0];
    const Vector normal = Unit(Cross(side, triangle[2] - triangle[0]));
    const Vector outward = Unit(Cross(Unit(side), normal));
    const double part = random.OneIn(2u) ? 0.25 * random.Below(5u) : random.Between(0.0, 1.0);
    const auto reach = [&](const Vector &direction) {
        const Vector along{Dot(FromGame(within.rotation.basisX), direction) * shape.radii.x,
                           Dot(FromGame(within.rotation.basisY), direction) * shape.radii.y,
                           Dot(FromGame(within.rotation.basisZ), direction) * shape.radii.z};
        return std::sqrt(Dot(along, along));
    };
    Vector middle = triangle[0] + side * part +
                    normal * (reach(normal) * 0.125 * (1u + random.Below(8u)));
    if (outside) {
        middle = middle + outward * (reach(outward) * random.Between(0.0, 1.2));
    }
    place.translation = ToGame(middle - FromGame(within.translation));
    if (random.OneIn(2u)) {
        for (float GmVec3::*axis : {&GmVec3::x, &GmVec3::y, &GmVec3::z}) {
            MoveByUlps(place.translation.*axis, static_cast<int>(random.Below(3u)) - 1);
        }
    }
    SignZeros(random, place.translation);
    return place;
}

// A place in which a corner of the box that a mesh gives a shape just meets a
// triangle, or nearly so.
GmIso4 BoxTouchingPlace(Random &random, const Map &map, const Car &car) {
    GmIso4 place;
    place.rotation = RandomTurn(random, RandomTurnKind(random));
    place.translation = {0.0f, 0.0f, 0.0f};
    const Shape &shape = car.shapes[random.Below(static_cast<std::uint32_t>(car.shapes.size()))];
    const GmIso4 within = shape.LocationIn(place);
    const std::uint32_t number = random.Below(static_cast<std::uint32_t>(map.triangles.size()));
    const GmMat3 &turn = map.turns[number];
    Vector middle = map.triangles[number][0];
    const std::uint32_t looseAxis = random.Below(3u);
    std::uint32_t axisNumber = 0u;
    for (GmVec3 GmMat3::*basis : {&GmMat3::basisX, &GmMat3::basisY, &GmMat3::basisZ}) {
        const Vector axis = FromGame(turn.*basis);
        const double half = std::fabs(Dot(FromGame(within.rotation.basisX), axis)) * shape.radii.x +
                            std::fabs(Dot(FromGame(within.rotation.basisY), axis)) * shape.radii.y +
                            std::fabs(Dot(FromGame(within.rotation.basisZ), axis)) * shape.radii.z;
        const double share = axisNumber++ == looseAxis ? random.Between(0.0, 1.0)
                                                       : random.Between(0.7, 1.001);
        middle = middle + axis * (random.OneIn(2u) ? -half * share : half * share);
    }
    place.translation = ToGame(middle - FromGame(within.translation));
    return place;
}

// A way to a place: from far off to just beside it and there, which leaves or
// just does not leave what the engine keeps around a car that stands; tick by
// tick through it; or away from it in ever larger steps and back.
std::vector<GmIso4> WayThrough(Random &random, const GmIso4 &place) {
    std::vector<GmIso4> way;
    const auto add = [&](const Vector &moved) {
        GmIso4 step = place;
        step.translation = ToGame(FromGame(place.translation) + moved);
        way.push_back(step);
    };
    const std::uint32_t kind = random.Below(16u);
    if (kind < 13u) {
        const double beside = random.SignedMagnitude(0.3, 0.45);
        const std::uint32_t axis = random.Below(3u);
        add({300.0, 0.0, 0.0});
        add({axis == 0u ? beside : 0.0, axis == 1u ? beside : 0.0, axis == 2u ? beside : 0.0});
    } else if (kind == 13u) {
        const Vector direction = RandomDirection(random);
        std::vector<double> distances;
        for (double at = 0.3; at < 1e8; at *= random.Between(1.3, 12.0)) {
            distances.push_back(at);
        }
        for (const double at : distances) {
            add(direction * at);
        }
        for (std::size_t left = distances.size(); left > 0u; --left) {
            add(direction * distances[left - 1u]);
        }
    } else {
        // The turn of a tick, as a rule less than a hundredth of a radian.
        Vector turn = RandomDirection(random);
        turn = turn * random.Magnitude(1e-4, 0.05);
        Vector speed = RandomDirection(random);
        speed = speed * random.Magnitude(1e-3, 2.0);
        const int before = static_cast<int>(random.Below(24u));
        const int after = static_cast<int>(random.Below(24u));
        for (int tick = -before; tick <= after; ++tick) {
            add(speed * tick);
            for (GmVec3 GmMat3::*basis : {&GmMat3::basisX, &GmMat3::basisY, &GmMat3::basisZ}) {
                const Vector turned = FromGame(place.rotation.*basis);
                way.back().rotation.*basis =
                        ToGame(Unit(turned + Cross(turn, turned) * tick));
            }
        }
    }
    add({});
    return way;
}

// ---- Comparing ---------------------------------------------------------------

bool SameBits(const GmVec3 &a, const GmVec3 &b) {
    const auto same = [](float x, float y) {
        return std::memcmp(&x, &y, sizeof(x)) == 0 || (std::isnan(x) && std::isnan(y));
    };
    return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z);
}

bool SameContact(const SHmsPhysicalCollision &a, const SHmsPhysicalCollision &b) {
    return SameBits(a.separation, b.separation) && SameBits(a.impulseNormal, b.impulseNormal) &&
           SameBits(a.contactPoint, b.contactPoint) && SameBits(a.extraNegated, b.extraNegated) &&
           a.localMaterialA.Index() == b.localMaterialA.Index() &&
           a.localMaterialB.Index() == b.localMaterialB.Index() &&
           a.materialA == b.materialA && a.materialB == b.materialB &&
           a.sphereMergePrimary == b.sphereMergePrimary && a.TreeA() == b.TreeA() &&
           a.TreeB() == b.TreeB() && a.CorpusA() == b.CorpusA() && a.CorpusB() == b.CorpusB() &&
           &a.CollisionGroupPair() == &b.CollisionGroupPair();
}

bool SameContacts(const CHmsCollisionBuffer &a, const CHmsCollisionBuffer &b) {
    if (a.PhysicalCollisionCount() != b.PhysicalCollisionCount()) {
        return false;
    }
    for (u32 index = 0u; index < a.PhysicalCollisionCount(); ++index) {
        if (!SameContact(*a.PhysicalCollisionAtOrNull(index), *b.PhysicalCollisionAtOrNull(index))) {
            return false;
        }
    }
    return true;
}

struct Totals {
    std::uint64_t places = 0u;
    std::uint64_t touching = 0u;
    std::uint64_t different = 0u;
    // Of the places, those whose contacts came from the packets.
    std::uint64_t plain = 0u;
    // Those with more than the packets hold.
    std::uint64_t queued = 0u;
    // Lists of contacts that are alike whose order was known.
    std::uint64_t ordered = 0u;
};

bool RunScene(std::uint64_t seed, Triangles kind, Totals &totals, bool ownCar = false) {
    Random random(seed);
    Map map;
    Car car;
    if (!MakeMap(random, kind, map)) {
        std::cerr << "seed " << seed << ": no map\n";
        return false;
    }
    // Stadium's car has no spheres.
    const bool stadium = kind == Triangles::Any && random.OneIn(2u);
    if (kind == Triangles::Round) {
        MakeRoundCar(random, car);
    } else {
        MakeCar(random, stadium, car, false, ownCar);
    }
    Zone zone(0u, nullptr);
    zone.AddCorpus(&map.body.corpus);
    zone.UpdateStaticCollisionTrees();
    CPlugTree &carTree = *car.body.corpus.CollisionTree();
    OptimizedCpuStaticSurfaceTransformCache cache;
    if (!cache.TryRebuild(zone) || !cache.CertifyForAdvance(zone, &carTree)) {
        std::cerr << "seed " << seed << ": the optimized engine did not take the map\n";
        return false;
    }
    // Whether both ways through the optimized engine agree with the reference.
    const auto compare = [&](const GmIso4 &place, int number) {
        car.body.corpus.SetLocation(place);
        // No engine depends on the floating-point status.
        CHmsCollisionBuffer expected;
        std::feclearexcept(FE_ALL_EXCEPT);
        zone.DetectCollisionsCorpus(expected, &car.body.corpus);
        const auto check = [&](const char *path, auto &&detect) {
            CHmsCollisionBuffer found;
            std::feclearexcept(FE_ALL_EXCEPT);
            detect(found);
            if (SameContacts(expected, found)) {
                return true;
            }
            if (++totals.different <= 20u) {
                std::cerr << "seed " << seed << " place " << number << " (" << path << "): "
                          << expected.PhysicalCollisionCount() << " contacts in the reference, "
                          << found.PhysicalCollisionCount() << " here\n";
            }
            return false;
        };
        const bool native = check("native", [&](CHmsCollisionBuffer &found) {
            zone.DetectCollisionsCorpusOptimizedCpuNativeBinary32Cached(
                    found, &car.body.corpus, cache);
        });
        if (native) {
            check("cached", [&](CHmsCollisionBuffer &found) {
                zone.DetectCollisionsCorpusOptimizedCpuCached(found, &car.body.corpus, cache);
            });
        }
        ++totals.places;
        totals.touching += expected.PhysicalCollisionCount() != 0u ? 1u : 0u;
    };
    // Draws of its own, so that the places stay the same.
    Random ways(~seed);
    for (int number = 0; number < PlacesPerScene; ++number) {
        if (kind == Triangles::Round) {
            compare(RoundPlace(random, map, car), number);
            continue;
        }
        if (random.OneIn(8u)) {
            // A wheel moves.
            const Shape &shape =
                    car.shapes[random.Below(static_cast<std::uint32_t>(car.shapes.size()))];
            PlaceShape(random, *shape.tree, stadium ? Turn::Level : RandomTurnKind(random),
                       FromGame(shape.tree->LocalIso().translation));
            carTree.UpdateBoundingBox(0);
        }
        if (kind == Triangles::Points) {
            // From far off, so that the engine keeps no more than it needs there.
            const GmIso4 place = BoxTouchingPlace(random, map, car);
            GmIso4 away = place;
            away.translation.x += 300.0f;
            compare(away, number);
            compare(place, number);
            continue;
        }
        const GmIso4 place = TouchingPlace(random, map, car);
        compare(place, number);
        if (ways.OneIn(2u)) {
            for (const GmIso4 &step : WayThrough(ways, place)) {
                compare(step, number);
            }
        }
    }
    return true;
}

// ---- Ticks -------------------------------------------------------------------

// A body without speeds: a trigger or a block that moves.
struct Other {
    Map map;

    Vector Location() const { return FromGame(map.body.corpus.LocationIso()->translation); }
    void MoveTo(const Vector &place) {
        GmIso4 location = *map.body.corpus.LocationIso();
        location.translation = ToGame(place);
        map.body.corpus.SetLocation(location);
    }
};

Vector PlaceNear(Random &random, const Map &map) {
    const Triangle &triangle =
            map.triangles[random.Below(static_cast<std::uint32_t>(map.triangles.size()))];
    return triangle[0] + RandomDirection(random) * random.Magnitude(0.1, 200.0);
}

bool MakeOther(Random &random, const Map &map, Other &other) {
    auto root = std::make_unique<CPlugTree>();
    const std::uint32_t count = 1u + random.Below(5u);
    CPlugTree *last = nullptr;
    for (std::uint32_t number = 0u; number < count; ++number) {
        std::unique_ptr<GmSurfMesh> mesh = MakeMesh(random, 5u, Triangles::Round);
        if (mesh == nullptr) {
            return false;
        }
        GmIso4 location;
        location.rotation = RandomTurn(random, RandomTurnKind(random));
        location.translation = ToGame(RandomVector(random, 20.0, 5.0, 20.0));
        const bool isWithin = last != nullptr && random.OneIn(4u);
        if (isWithin) {
            // Its triangles are not where the map then says, which only makes
            // some places less interesting.
            AddMesh(other.map, *last, std::move(mesh), location);
        } else {
            AddMesh(other.map, *root, std::move(mesh), location);
            last = root->GetChild(root->GetChildCount() - 1u);
        }
    }
    const bool trigger = random.OneIn(2u);
    other.map.body.Take(std::move(root), trigger ? static_cast<CHmsItem::ECollisionGroup>(1u)
                                                 : CHmsItem::ECollisionGroup_Static);
    other.map.body.item->SetIsCollisionStatic(false);
    GmIso4 location;
    location.rotation = RandomTurn(random, Turn::None);
    location.translation = ToGame(PlaceNear(random, map));
    other.map.body.corpus.SetLocation(location);
    return true;
}

#if FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS
// Whether the list has the same contacts in any order.
bool IsListOf(const OptimizedCpuPassContacts::List &list,
              const OptimizedCpuPacketContactOwners &owners,
              const CHmsCollisionBuffer &expected) {
    if (list.count != expected.PhysicalCollisionCount()) {
        return false;
    }
    std::vector<bool> taken(list.count, false);
    for (std::size_t entry = 0u; entry < list.count; ++entry) {
        const SHmsPhysicalCollision contact =
                list.entries[entry].packet->CollisionOf(list.entries[entry].pair, owners);
        std::size_t index = 0u;
        while (index < list.count &&
               (taken[index] || !SameContact(contact, *expected.PhysicalCollisionAtOrNull(
                                                              static_cast<u32>(index))))) {
            ++index;
        }
        if (index == list.count) {
            return false;
        }
        taken[index] = true;
    }
    return true;
}

// Whether the list of up to four contacts of one packet is the other one.
bool IsSameList(const OptimizedCpuPassContacts::ShortList &few,
                const OptimizedCpuPassContacts::List &list) {
    if (few.count != list.count) {
        return false;
    }
    for (std::size_t index = 0u; index < few.count; ++index) {
        const OptimizedCpuPassContacts::Entry one = few.At(index);
        const OptimizedCpuPassContacts::Entry other = list.At(index);
        if (one.packet != other.packet || one.pair != other.pair ||
            one.lane != other.lane) {
            return false;
        }
    }
    return true;
}

bool HasNaN(const CHmsCollisionBuffer &contacts) {
    for (u32 index = 0u; index < contacts.PhysicalCollisionCount(); ++index) {
        const SHmsPhysicalCollision &contact = *contacts.PhysicalCollisionAtOrNull(index);
        for (const GmVec3 &vector :
             {contact.separation, contact.impulseNormal, contact.contactPoint}) {
            if (std::isnan(vector.x) || std::isnan(vector.y) || std::isnan(vector.z)) {
                return true;
            }
        }
    }
    return false;
}

// Whether the list's order, if it knows one, is that of the response.
bool IsInOrder(const OptimizedCpuPassContacts::List &list,
               const OptimizedCpuPacketContactOwners &owners,
               const CHmsCollisionBuffer &expected) {
    OptimizedCpuPassContacts::Order order;
    if (list.count == 0u || OptimizedCpuPassContacts::OrderOf(list, order) == nullptr) {
        return true;
    }
    CHmsCollisionBuffer sorted;
    for (u32 index = 0u; index < expected.PhysicalCollisionCount(); ++index) {
        sorted.AddPhysicalCollision(*expected.PhysicalCollisionAtOrNull(index));
    }
    sorted.SortForCollisionResponse();
    for (std::size_t index = 0u; index < list.count; ++index) {
        const OptimizedCpuPassContacts::Entry &entry = list.entries[order[index]];
        if (!SameContact(entry.packet->CollisionOf(entry.pair, owners),
                         *sorted.PhysicalCollisionAtOrNull(static_cast<u32>(index)))) {
            return false;
        }
    }
    return true;
}
#endif

#if FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS
// Packets of contacts of few values, so that many are alike in all that the sort
// of the response looks at, as on blocks that share a side: each must go where
// merging and sorting put it. A number of its own tells them apart.
void RunAlike(std::uint64_t seed, Totals &totals) {
    Random random(seed ^ 0x616c696bu);
    std::array<CPlugTree, 10u> trees;
    std::array<CHmsCorpus, 3u> corpora;
    std::array<CHmsItem::SHmsCollisionGroupPair, 2u> groupPairs;
    CPlugSurface surface;
    surface.SetMaterialCount(4u);
    for (std::uint32_t material = 0u; material < 4u; ++material) {
        surface.SetMaterialAt(material, &Material(material));
    }
    OptimizedCpuPacketContactOwners owners;
    owners.movingCorpus = &corpora[0u];
    std::array<SHmsSphereBufferContact, 8u> buffers;
    for (std::size_t lane = 0u; lane < 8u; ++lane) {
        owners.buffers[lane] = &buffers[lane];
        owners.trees[lane] = &trees[lane];
        owners.surfaces[lane] = &surface;
    }
    const auto value = [&random] {
        constexpr std::array<float, 6u> Values = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 2.0f};
        return random.OneIn(256u) ? std::numeric_limits<float>::quiet_NaN()
                                  : Values[random.Below(6u)];
    };
    const auto vector = [&value] { return GmVec3{value(), value(), value()}; };
    // More than a list holds, by their objects.
    for (int number = 0; number < 40; ++number) {
        CHmsCollisionBuffer sorted;
        const std::uint32_t count = 9u + random.Below(90u);
        for (std::uint32_t index = 0u; index < count; ++index) {
            SHmsPhysicalCollision contact;
            contact.separation = {value(), 0.0f, 0.0f};
            contact.impulseNormal = {0.0f, value(), 0.0f};
            contact.contactPoint = {random.OneIn(2u) ? value() : static_cast<float>(index), value(),
                                    0.0f};
            contact.sphereMergePrimary = random.OneIn(2u);
            contact.localMaterialA =
                    GmLocalMaterialIndex::FromIndex(static_cast<std::uint16_t>(index));
            sorted.AddPhysicalCollision(contact);
        }
        forevervalidator::simulation::LongOrder order;
        const unsigned char *const places = forevervalidator::simulation::LongSortOrder(
                sorted.PhysicalCollisionAtOrNull(0u), count, order);
        sorted.SortForCollisionResponse();
        for (std::uint32_t index = 0u; index < count; ++index) {
            if (places == nullptr ||
                sorted.PhysicalCollisionAtOrNull(index)->localMaterialA.Index() != places[index]) {
                ++totals.different;
                std::cerr << "seed " << seed << ": " << count << " contacts in another order\n";
                break;
            }
        }
    }
    auto contacts = std::make_unique<OptimizedCpuPassContacts>();
    for (int number = 0; number < 200; ++number) {
        contacts->Forget();
        std::array<GmCollision, 3u> kinds;
        for (GmCollision &kind : kinds) {
            kind.separation = vector();
            kind.impulseNormal = vector();
            kind.contactPoint = vector();
        }
        std::uint16_t own = 0u;
        const std::uint32_t packets = 1u + random.Below(4u);
        for (std::uint32_t left = packets; left > 0u; --left) {
            OptimizedCpuPassContacts::Packet &packet = contacts->Next(owners);
            const std::size_t body = random.Below(2u);
            packet.staticCorpus = &corpora[1u + body];
            packet.staticTree = &trees[8u + body];
            packet.groupPair = &groupPairs[random.OneIn(4u) ? 1u : 0u];
            packet.staticSurface = &surface;
            packet.isInRows = random.OneIn(3u);
            packet.hits = 0u;
            packet.hitLanes = 0u;
            packet.laneBits = 0u;
            packet.faces = random.Below(256u);
            for (std::size_t pair = 0u; pair < 8u; ++pair) {
                const std::uint32_t lane = random.Below(8u);
                packet.lanes[pair] = static_cast<std::uint8_t>(lane);
                packet.laneBits |= std::uint64_t{1u} << (8u * pair + lane);
                if (random.OneIn(3u)) {
                    packet.hits |= 1u << pair;
                    packet.hitLanes |= 1u << lane;
                }
                GmCollision contact = kinds[random.Below(3u)];
                if (random.OneIn(4u)) {
                    (random.OneIn(2u) ? contact.separation : contact.impulseNormal) = vector();
                }
                // Merging leaves an edge out for a face next to it.
                contact.extraNegated =
                        ToGame(RandomVector(random, 1.0, 1.0, 1.0));
                contact.localMaterialA = GmLocalMaterialIndex::FromIndex(own++);
                contact.localMaterialB = GmLocalMaterialIndex::FromIndex(
                        static_cast<std::uint16_t>(random.Below(4u)));
                contact.materialA = Material(random.Below(4u)).SurfaceMaterialId();
                contact.sphereMergePrimary = ((packet.faces >> pair) & 1u) != 0u;
                if (packet.isInRows) {
                    new (packet.rows[pair]) GmCollision(contact);
                    continue;
                }
                const auto write = [pair](float (&columns)[3u][8u], const GmVec3 &from) {
                    columns[0u][pair] = from.x;
                    columns[1u][pair] = from.y;
                    columns[2u][pair] = from.z;
                };
                write(packet.separation, contact.separation);
                write(packet.impulseNormal, contact.impulseNormal);
                write(packet.contactPoint, contact.contactPoint);
                write(packet.extraNegated, contact.extraNegated);
                packet.localMaterials[pair] =
                        contact.localMaterialA.Index() |
                        static_cast<std::uint32_t>(contact.localMaterialB.Index()) << 16u;
                packet.surfaceMaterials[pair] =
                        static_cast<std::uint32_t>(contact.materialA) |
                        (contact.sphereMergePrimary
                                 ? OptimizedCpuPassContacts::Packet::IsPrimary : 0u);
            }
            packet.faces &= packet.hits;
            if (packet.hits != 0u) {
                contacts->Keep();
            }
        }
        OptimizedCpuPassContacts::List list;
        if (contacts->IsEmpty() || !contacts->ListInto(&list)) {
            continue;
        }
        // Merging empties them.
        auto merged = std::make_unique<OptimizedCpuPassContacts>(*contacts);
        CHmsCollisionBuffer expected;
        merged->MergeInto(owners, expected);
        OptimizedCpuPassContacts::Order order;
        const bool isKnown = OptimizedCpuPassContacts::OrderOf(list, order) != nullptr;
        totals.ordered += isKnown ? 1u : 0u;
        if (!IsListOf(list, owners, expected) || !IsInOrder(list, owners, expected) ||
            (!isKnown && !HasNaN(expected))) {
            if (++totals.different <= 20u) {
                std::cerr << "seed " << seed << " list " << number << ": " << list.count
                          << " contacts in another order than the reference's\n";
            }
        }
    }
}
#endif

bool RunTicks(std::uint64_t seed, Totals &totals) {
    Random random(seed ^ 0x7469636bu);
    // Some maps have many blocks in one place.
    Random stacks(seed ^ 0x73746163u);
    const std::uint32_t copies = stacks.OneIn(4u) ? 2u + stacks.Below(12u) : 1u;
    Map map;
    Car car;
    if (!MakeMap(random, Triangles::Any, map, copies)) {
        std::cerr << "seed " << seed << " (ticks): no map\n";
        return false;
    }
    const bool stadium = random.OneIn(2u);
    MakeCar(random, stadium, car, !random.OneIn(4u), HasOwnCar(seed));
    if (!stadium && random.OneIn(2u)) {
        // The axes of a shape are not quite turned ones, as in an archive.
        for (std::uint32_t left = 1u + random.Below(2u); left > 0u; --left) {
            CPlugTree &tree = *car.shapes[random.Below(
                    static_cast<std::uint32_t>(car.shapes.size()))].tree;
            GmIso4 location = tree.LocalIso();
            const double most = random.Magnitude(1e-6, 3e-3);
            for (GmVec3 GmMat3::*basis :
                 {&GmMat3::basisX, &GmMat3::basisY, &GmMat3::basisZ}) {
                location.rotation.*basis = ToGame(FromGame(location.rotation.*basis) +
                                                  RandomDirection(random) * most);
            }
            tree.SetLocation(location);
        }
    }
    // Of its own, too: whether the shapes stand straight in the car, as those of
    // the game's other cars do, and whether a pass is asked for its packets.
    Random straights(seed ^ 0x73747261u);
    const auto straighten = [](CPlugTree &tree) {
        GmIso4 location = tree.LocalIso();
        location.rotation = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
        tree.SetLocation(location);
    };
    const bool isStraight = !stadium && straights.OneIn(2u);
    if (isStraight) {
        for (const Shape &shape : car.shapes) {
            straighten(*shape.tree);
        }
    }
    std::vector<std::unique_ptr<Other>> others;
    for (std::uint32_t left = random.Below(4u); left > 0u; --left) {
        others.push_back(std::make_unique<Other>());
        if (!MakeOther(random, map, *others.back())) {
            return false;
        }
    }
    // Of its own, so that the scenes of a seed stay as they are.
    Random exchanges(seed ^ 0x65786368u);
    Car spare;
    const bool spareIsStadium = exchanges.OneIn(2u);
    MakeCar(exchanges, spareIsStadium, spare, !exchanges.OneIn(4u), HasOwnCar(seed));
    const bool exchanged = exchanges.OneIn(3u);
    CHmsDyna dyna;
    CHmsCorpus &corpus = car.body.corpus;
    corpus.SetDynamics(&dyna);
    Zone zone(0u, nullptr);
    zone.AddCorpus(&map.body.corpus);
    for (std::unique_ptr<Other> &other : others) {
        zone.AddCorpus(&other->map.body.corpus);
    }
    zone.AddCorpus(&corpus);
    zone.UpdateStaticCollisionTrees();
    Car *driven = &car;
    CPlugTree *carTree = corpus.CollisionTree();
    OptimizedCpuStaticSurfaceTransformCache cache;
    forevervalidator::simulation::OptimizedCpuVehicleCollisionBoundsPlan bounds;
    if (!cache.TryRebuild(zone) || !cache.CertifyForAdvance(zone, carTree)) {
        std::cerr << "seed " << seed << " (ticks): the optimized engine did not take the map\n";
        return false;
    }
    bounds.Build(*carTree);
    const auto boxesOfTree = [&] {
        std::vector<GmBoxAligned> boxes{carTree->Box()};
        for (const Shape &shape : driven->shapes) {
            boxes.push_back(shape.tree->Box());
        }
        return boxes;
    };
    const auto tell = [&](int number, const char *what, u32 expected, u32 found) {
        if (++totals.different <= 20u) {
            std::cerr << "seed " << seed << " tick " << number << ": " << what << ", " << expected
                      << " contacts in the reference, " << found << " here\n";
        }
    };
    const auto anyPlace = [&] {
        if (!others.empty() && random.OneIn(3u)) {
            const Other &other =
                    *others[random.Below(static_cast<std::uint32_t>(others.size()))];
            GmIso4 place = TouchingPlace(random, other.map, *driven);
            place.translation = ToGame(FromGame(place.translation) + other.Location());
            return place;
        }
        return TouchingPlace(random, map, *driven);
    };

    OptimizedCpuCarTick &tick = cache.CarTick();
    GmIso4 place = anyPlace();
    for (int number = 0; number < 60; ++number) {
        if (!others.empty() && random.OneIn(4u)) {
            others[random.Below(static_cast<std::uint32_t>(others.size()))]->MoveTo(
                    PlaceNear(random, map));
        }
        dyna.SetLinearSpeed(random.OneIn(4u) ? GmVec3{0.0f, 0.0f, 0.0f}
                                             : ToGame(RandomVector(random, 50.0, 10.0, 50.0)));
        dyna.CurrentState() = dyna.WriteState();
        if (random.OneIn(8u)) {
            // The map gives the car another size.
            const double size = random.Between(0.7, 1.4);
            for (Shape &shape : driven->shapes) {
                shape.radii = shape.radii * size;
                shape.tree->Surface()->GeometryNode()->SetRadii(ToGame(shape.radii));
            }
            bounds.Build(*carTree);
        }
        if (exchanged && exchanges.OneIn(8u)) {
            // The map gives the race another car. The cache only hears of it
            // when the next advance begins.
            driven = driven == &car ? &spare : &car;
            corpus.Item()->SetSolid(driven->body.solid);
            carTree = corpus.CollisionTree();
            bounds.Build(*carTree);
            if (exchanges.OneIn(3u)) {
                cache.CertifyForRuntimeAdvance(zone, carTree);
            }
        }
        carTree->UpdateBoundingBox(0);
        zone.PrepareCollisions();
        tick.Begin(&bounds);
        const Vector carSpeed = FromGame(dyna.CurrentState().linearSpeed);
        const float squaredSpeed = static_cast<float>(Dot(carSpeed, carSpeed));
        if (!tick.Plan(zone, corpus, cache, squaredSpeed, random.OneIn(8u))) {
            tick.End();
        }
        std::vector<GmBoxAligned> boxes = boxesOfTree();
        const Vector speed = RandomDirection(random) * random.Magnitude(1e-3, 2.0);
        std::uint32_t passes = random.Below(9u);
        // Sometimes the car comes to another body from where none is.
        const bool comesNear = !others.empty() && exchanges.OneIn(3u);
        const Vector approach =
                RandomDirection(exchanges) * exchanges.Magnitude(0.1, 0.9);
        if (comesNear) {
            passes = 8u + exchanges.Below(17u);
        }
        if (comesNear) {
            const Other &other =
                    *others[exchanges.Below(static_cast<std::uint32_t>(others.size()))];
            place = TouchingPlace(exchanges, other.map, *driven);
            place.translation = ToGame(FromGame(place.translation) + other.Location() -
                                       approach * static_cast<double>(passes));
        }
        for (std::uint32_t pass = passes; pass > 0u; --pass) {
            const std::uint32_t kind = random.Below(8u);
            if (comesNear) {
                place.translation = ToGame(FromGame(place.translation) + approach);
            } else if (kind < 2u) {
                place = anyPlace();
            } else if (kind < 5u) {
                place.translation = ToGame(FromGame(place.translation) + speed);
            }
            if (kind != 7u && kind != 6u && random.OneIn(2u)) {
                // A wheel moves.
                const Shape &shape =
                        driven->shapes[random.Below(static_cast<std::uint32_t>(driven->shapes.size()))];
                const bool isStadium = driven == &car ? stadium : spareIsStadium;
                PlaceShape(random, *shape.tree,
                           isStadium ? Turn::Level : RandomTurnKind(random),
                           FromGame(shape.tree->LocalIso().translation));
                if (isStraight && driven == &car && !straights.OneIn(16u)) {
                    straighten(*shape.tree);
                }
            }
            dyna.CurrentState().rotation = place.rotation;
            dyna.CurrentState().position = place.translation;
            carTree->UpdateBoundingBox(0);
            boxes = boxesOfTree();
            CHmsCollisionBuffer expected;
            std::feclearexcept(FE_ALL_EXCEPT);
            zone.DetectCollisionsCorpus(expected, &corpus);

            const GmBoxAligned nowhere{{0.0f, -3e7f, 0.0f}, {0.0f, 0.0f, 0.0f}};
            carTree->SetTreeBounds(nowhere);
            for (const Shape &shape : driven->shapes) {
                shape.tree->SetTreeBounds(nowhere);
            }
            bounds.RefreshRuntimeCertified();
            CHmsCollisionBuffer found;
            std::feclearexcept(FE_ALL_EXCEPT);
            const OptimizedCpuPassContacts *plain = nullptr;
#if FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS
            // The contacts of a pass that the engine takes from the packets.
            if (!straights.OneIn(4u)) {
                plain = tick.FindContactsOfPlainCar(
                        zone, corpus, OptimizedCpuCarRest::Columns::Of(place.rotation),
                        OptimizedCpuCarRest::Vector::Of(place.translation), nullptr);
            }
            if (plain != nullptr) {
                ++totals.plain;
                OptimizedCpuPassContacts::List list;
                if (plain->ListInto(&list) &&
                    (!IsListOf(list, tick.shapes.owners, expected) ||
                     !IsInOrder(list, tick.shapes.owners, expected))) {
                    tell(number, "listed", expected.PhysicalCollisionCount(),
                         static_cast<u32>(list.count));
                }
                OptimizedCpuPassContacts::ShortList few;
                if (plain->ListInto(&few) && !IsSameList(few, list)) {
                    tell(number, "listed as few",
                         static_cast<u32>(list.count),
                         static_cast<u32>(few.count));
                }
                tick.shapes.contacts.MergeInto(tick.shapes.owners, found);
            }
#endif
            if (plain == nullptr && zone.HasQueuedSphereContacts()) {
                ++totals.queued;
                zone.MergeQueuedSphereContacts(found);
            } else if (plain == nullptr) {
                zone.DetectCollisionsCorpusOptimizedCpuNativeBinary32Cached(
                        found, &corpus, cache);
            }
            if (!SameContacts(expected, found)) {
                tell(number, "contacts", expected.PhysicalCollisionCount(),
                     found.PhysicalCollisionCount());
            }
            ++totals.places;
            totals.touching += expected.PhysicalCollisionCount() != 0u ? 1u : 0u;
        }
        tick.End();
        const std::vector<GmBoxAligned> boxesAfter = boxesOfTree();
        for (std::size_t index = 0u; index < boxes.size(); ++index) {
            if (!SameBits(boxes[index].center, boxesAfter[index].center) ||
                !SameBits(boxes[index].halfExtents, boxesAfter[index].halfExtents)) {
                tell(number, "boxes", 0u, 0u);
                break;
            }
        }
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    std::vector<std::uint64_t> seeds;
    std::uint64_t first = 0u;
    std::uint64_t scenes = 500u;
    if (argc == 3) {
        first = std::strtoull(argv[1], nullptr, 10);
        scenes = std::strtoull(argv[2], nullptr, 10);
    } else {
        seeds.assign(std::begin(KnownSeeds), std::end(KnownSeeds));
        first = std::random_device{}();
    }
    std::cout << "seeds " << first << " to " << first + scenes - 1u << '\n' << std::flush;

    const tmnf::simulation::DeterministicExecutionScope scope;
    if (!scope.Established()) {
        std::cerr << "the floating-point environment could not be set\n";
        return 1;
    }
    Totals totals;
    bool complete = true;
    for (const std::uint64_t seed : seeds) {
        complete = RunScene(seed, Triangles::Any, totals) && complete;
    }
    if (!seeds.empty()) {
        for (const std::uint64_t seed : PointSeeds) {
            complete = RunScene(seed, Triangles::Points, totals) && complete;
        }
        for (const std::uint64_t seed : RoundSeeds) {
            complete = RunScene(seed, Triangles::Round, totals) && complete;
        }
    }
    for (std::uint64_t number = 0u; number < scenes; ++number) {
        complete = RunScene(first + number, Triangles::Any, totals,
                            HasOwnCar(first + number)) &&
                complete;
        if (number % 8u == 0u) {
            complete = RunScene(first + number, Triangles::Points, totals) && complete;
        } else if (number % 8u == 4u) {
            complete = RunScene(first + number, Triangles::Round, totals) && complete;
        }
        if (number % 2u == 0u) {
            complete = RunTicks(first + number, totals) && complete;
        }
#if FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS
        RunAlike(first + number, totals);
#endif
    }
    std::cout << totals.places << " places, " << totals.touching << " with contacts, "
              << totals.plain << " answered from the packets, "
              << totals.queued << " with more than they hold, "
              << totals.ordered << " lists of contacts like each other, "
              << totals.different << " with other contacts than the reference\n";
    return complete && totals.different == 0u ? 0 : 1;
}
