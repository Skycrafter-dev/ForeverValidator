// Contacts that only the innermost boxes allow.
//
// The game walks down a tree of boxes, among the map's surfaces and among the
// triangles of a mesh, and leaves a branch at the first box that a shape's box
// misses. An archived box may leave out up to 1/1024 of what lies in it, on every
// level of the tree, and each test rounds on its own. So a shape that touches a
// triangle and meets the triangle's box can still miss a box around that one, and
// then the reference has no contact there. The optimized engine must agree.
//
// Every seed makes meshes with trees of its own whose boxes stick out like that,
// puts a few of them side by side, near the origin or far from it, and brings a
// car to where a shape only just touches the outermost face, edge or corner of a
// triangle from the side on which some box around it ends.
//
//   (no arguments)       some scenes, the same ones each time
//   FIRST_SEED SCENES    that many scenes from there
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
#include <string>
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
#include "simulation/backends/optimized_cpu/optimized_cpu_static_surface_transform_cache.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_collision_bounds_plan.h"
#include "simulation/runtime/replay_deterministic_execution.h"
#if __has_include("simulation/backends/optimized_cpu/optimized_cpu_car_tick.h")
#include "simulation/backends/optimized_cpu/optimized_cpu_car_tick.h"
#define FV_HAS_CAR_TICK 1
#else
#define FV_HAS_CAR_TICK 0
#endif

namespace {

using Zone = CHmsCollisionManager::SZone;

constexpr int PlacesPerScene = 200;
constexpr double MostLeftOut = 1.0 / 1024.0;

// Only operations that IEEE 754 defines, so the scenes are the same everywhere.
class Random {
public:
    explicit Random(std::uint64_t seed) : state_(seed * 0x9e6c63d0876a9a4bull + 1u) {}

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
        return low + (high - low) * (static_cast<double>(Next() >> 11u) / 9007199254740992.0);
    }
    // Powers of two between them are about equally likely.
    double Magnitude(double low, double high) {
        std::uint32_t powers = 1u;
        for (double at = low * 2.0; at < high; at *= 2.0) {
            ++powers;
        }
        double value = low;
        for (std::uint32_t power = Below(powers); power > 0u; --power) {
            value *= 2.0;
        }
        return std::min(high, value * Between(1.0, 2.0));
    }

private:
    std::uint64_t state_;
};

using Vector = std::array<double, 3u>;

Vector operator+(const Vector &a, const Vector &b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vector operator-(const Vector &a, const Vector &b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vector operator*(const Vector &a, double f) { return {a[0] * f, a[1] * f, a[2] * f}; }
double Dot(const Vector &a, const Vector &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vector FromGame(const GmVec3 &a) { return {a.x, a.y, a.z}; }
GmVec3 ToGame(const Vector &a) {
    return {static_cast<float>(a[0]), static_cast<float>(a[1]), static_cast<float>(a[2])};
}
Vector Turned(const GmMat3 &turn, const Vector &a) {
    return FromGame(turn.basisX) * a[0] + FromGame(turn.basisY) * a[1] + FromGame(turn.basisZ) * a[2];
}
Vector RandomVector(Random &random, double x, double y, double z) {
    return Vector{random.Between(-x, x), random.Between(-y, y), random.Between(-z, z)};
}

GmMat3 NoTurn() {
    GmMat3 turn;
    turn.basisX = {1.0f, 0.0f, 0.0f};
    turn.basisY = {0.0f, 1.0f, 0.0f};
    turn.basisZ = {0.0f, 0.0f, 1.0f};
    return turn;
}

// Not at all, by quarters about the vertical axis, about it, or any way.
GmMat3 RandomTurn(Random &random, std::uint32_t kind) {
    GmMat3 turn = NoTurn();
    if (kind == 1u) {
        constexpr float Cosines[4] = {1.0f, 0.0f, -1.0f, 0.0f};
        const std::uint32_t quarter = random.Below(4u);
        turn.basisX = {Cosines[quarter], 0.0f, Cosines[(quarter + 3u) % 4u]};
        turn.basisZ = {-Cosines[(quarter + 3u) % 4u], 0.0f, Cosines[quarter]};
    } else if (kind >= 2u) {
        const double tilt = kind == 2u ? 0.0 : 1.0;
        Vector q = RandomVector(random, tilt, 1.0, tilt);
        double w = random.Between(-1.0, 1.0);
        const double length = std::sqrt(Dot(q, q) + w * w) + 1e-30;
        q = q * (1.0 / length);
        w /= length;
        turn.basisX = ToGame({1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]), 2.0 * (q[0] * q[1] + w * q[2]),
                              2.0 * (q[0] * q[2] - w * q[1])});
        turn.basisY = ToGame({2.0 * (q[0] * q[1] - w * q[2]), 1.0 - 2.0 * (q[0] * q[0] + q[2] * q[2]),
                              2.0 * (q[1] * q[2] + w * q[0])});
        turn.basisZ = ToGame({2.0 * (q[0] * q[2] + w * q[1]), 2.0 * (q[1] * q[2] - w * q[0]),
                              1.0 - 2.0 * (q[0] * q[0] + q[1] * q[1])});
    }
    return turn;
}

CPlugMaterial &Material(std::size_t index) {
    static const std::array<CMwNodRef<CPlugMaterial>, 4u> materials = [] {
        std::array<CMwNodRef<CPlugMaterial>, 4u> made;
        for (std::size_t number = 0u; number < made.size(); ++number) {
            made[number] = CMwNodRef<CPlugMaterial>(new CPlugMaterial());
            made[number]->SetSurfaceMaterialId(static_cast<EPlugSurfaceMaterialId>(number + 1u));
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
    Vector radii{};
};

enum CarKind : std::uint32_t { StadiumCar, OtherCar, OneShape, CarKinds };
constexpr const char *CarNames[CarKinds] = {"Stadium's car", "other cars", "one shape"};

struct Car {
    CarKind kind = StadiumCar;
    std::vector<Shape> shapes;
    Body body;
};

void MakeCar(Random &random, CarKind kind, Car &car) {
    car.kind = kind;
    auto root = std::make_unique<CPlugTree>();
    const std::uint32_t count =
            kind == StadiumCar ? 8u : kind == OneShape ? 1u : 2u + random.Below(8u);
    for (std::uint32_t number = 0u; number < count; ++number) {
        const bool wheel = number < 4u;
        Shape shape;
        std::unique_ptr<GmSurf> geometry;
        if (kind != StadiumCar && random.OneIn(2u)) {
            auto made = std::make_unique<GmSurfSphere>();
            made->radius = static_cast<float>(random.Magnitude(0.1, 2.0));
            shape.radii = {made->radius, made->radius, made->radius};
            geometry = std::move(made);
        } else {
            auto made = std::make_unique<GmSurfEllipsoid>();
            made->radii = kind == StadiumCar && wheel
                    ? GmVec3{0.182f, 0.364f, 0.364f}
                    : ToGame(Vector{random.Between(0.2, 0.7), random.Between(0.2, 0.6),
                                    random.Between(0.3, 2.0)});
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
        GmIso4 location;
        location.rotation = RandomTurn(random, kind == StadiumCar ? (wheel ? 2u : 0u) : random.Below(4u));
        location.translation = kind == StadiumCar && wheel
                ? GmVec3{number % 2u != 0u ? 0.86f : -0.86f, 0.35f, number < 2u ? 1.78f : -1.21f}
                : ToGame(RandomVector(random, 1.0, 0.5, 1.8));
        tree->SetUseLocation(1);
        tree->SetLocation(location);
        if (kind == OtherCar && number > 0u && random.OneIn(3u)) {
            const Shape &other = car.shapes[random.Below(number)];
            shape.around = other.around == nullptr ? other.tree : nullptr;
        }
        (shape.around != nullptr ? shape.around : root.get())->AddOwnedChild(std::move(tree));
        car.shapes.push_back(shape);
    }
    car.body.Take(std::move(root), CHmsItem::ECollisionGroup_Dynamic);
}

// ---- Meshes with trees of their own ------------------------------------------

using Triangle = std::array<Vector, 3u>;

struct Bounds {
    Vector low{1e300, 1e300, 1e300};
    Vector high{-1e300, -1e300, -1e300};

    void Take(const Vector &point) {
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            low[axis] = std::min(low[axis], point[axis]);
            high[axis] = std::max(high[axis], point[axis]);
        }
    }
};

Bounds EndsOf(const GmBoxAligned &box) {
    return {FromGame(box.center) - FromGame(box.halfExtents),
            FromGame(box.center) + FromGame(box.halfExtents)};
}

struct Tree {
    Random &random;
    const std::vector<Bounds> &triangles;
    double leftOut;  // of 1/1024, on each side of each box at most
    bool chain;
    std::vector<GmMeshOctreeCell> cells;

    GmBoxAligned Box(const Bounds &inside) {
        Bounds box = inside;
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const auto cut = [&] {
                return random.OneIn(3u) ? 0.0 : random.Between(random.OneIn(2u) ? 0.9 : -0.2, 1.0) * leftOut * MostLeftOut;
            };
            box.low[axis] += cut();
            box.high[axis] -= cut();
            if (box.high[axis] < box.low[axis]) {
                box.low[axis] = box.high[axis] = 0.5 * (box.low[axis] + box.high[axis]);
            }
        }
        return {ToGame((box.low + box.high) * 0.5), ToGame((box.high - box.low) * 0.5)};
    }

    // The cells of these triangles, and the ends of the first one's box.
    Bounds Add(std::vector<u32> indices) {
        const std::size_t at = cells.size();
        if (indices.size() == 1u) {
            const GmBoxAligned box = Box(triangles[indices[0]]);
            cells.push_back(GmMeshOctreeCell::Triangle(box, indices[0]));
            return EndsOf(box);
        }
        cells.push_back(GmMeshOctreeCell::Branch({}));
        std::size_t axis = random.Below(3u);
        std::sort(indices.begin(), indices.end(), [&](u32 a, u32 b) {
            const double x = triangles[a].low[axis] + triangles[a].high[axis];
            const double y = triangles[b].low[axis] + triangles[b].high[axis];
            return x < y || (!(y < x) && a < b);
        });
        const std::size_t part = chain ? 1u + (random.OneIn(8u) ? indices.size() / 2u : 0u)
                                       : 1u + random.Below(static_cast<std::uint32_t>(indices.size() - 1u));
        const auto middle = indices.begin() + static_cast<std::ptrdiff_t>(std::min(part, indices.size() - 1u));
        const Bounds first = Add({indices.begin(), middle});
        Bounds all = Add({middle, indices.end()});
        all.Take(first.low);
        all.Take(first.high);
        const GmBoxAligned box = Box(all);
        cells[at].SetBounds(box);
        cells[at].SetSubtreeEntryCount(static_cast<u32>(cells.size() - at));
        return EndsOf(box);
    }
};

struct MadeMesh {
    std::unique_ptr<GmSurfMesh> mesh;
    bool ownTree = false;
};

// In a loose one no box but the triangles' own ever stops a search.
MadeMesh MakeMesh(Random &random, double size, bool loose) {
    std::vector<GmVec3> vertices;
    std::vector<GmSurfMeshTriangle> triangles;
    std::vector<Bounds> bounds;
    const std::uint32_t count = random.OneIn(6u) ? 60u + random.Below(80u) : 1u + random.Below(24u);
    const Vector offset = random.OneIn(2u) ? Vector{} : RandomVector(random, size, size, size);
    const auto grid = [&](double step) {
        return step * (static_cast<double>(random.Below(9u)) - 4.0) * 0.25;
    };
    while (triangles.size() < count) {
        // Flat on one of a few planes across an axis, or leaning on one by an
        // edge or a corner.
        const std::size_t across = random.OneIn(2u) ? 1u : random.Below(3u);
        const double level = grid(size) * 0.5;
        const std::uint32_t lean = random.Below(4u);
        Vector middle{};
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            middle[axis] = axis == across ? level : grid(size);
        }
        Bounds box;
        GmSurfMeshTriangle triangle;
        const u32 first = static_cast<u32>(vertices.size());
        for (std::uint32_t corner = 0u; corner < 3u; ++corner) {
            Vector point = middle;
            point[(across + 1u) % 3u] += random.Between(-0.5, 0.5) * size;
            point[(across + 2u) % 3u] += random.Between(-0.5, 0.5) * size;
            if (lean == 1u && corner == 2u) {
                point[across] += random.Between(-0.3, 0.3) * size;
            } else if (lean == 2u) {
                point[across] += random.Between(-0.2, 0.2) * size;
            }
            vertices.push_back(ToGame(point + offset));
            box.Take(FromGame(vertices.back()));
        }
        triangle.vertexIndex = {first, first + 1u, first + 2u};
        triangle.material = GmLocalMaterialIndex::FromIndex(static_cast<std::uint16_t>(random.Below(4u)));
        triangles.push_back(triangle);
        bounds.push_back(box);
    }
    MadeMesh made;
    made.mesh = std::make_unique<GmSurfMesh>();
    if (!made.mesh->SetGeometry(vertices, triangles)) {
        return {};
    }
    for (u32 index = 0u; index < count; ++index) {
        triangles[index] = made.mesh->Triangle(index);  // with its plane
    }
    Tree tree{random, bounds, random.OneIn(4u) ? 0.02 : 0.98, random.OneIn(5u), {}};
    std::vector<u32> all;
    for (u32 index = 0u; index < count; ++index) {
        all.push_back(index);
    }
    if (count == 1u) {
        tree.cells.push_back(GmMeshOctreeCell::Branch({}));
        const Bounds inside = tree.Add(all);
        tree.cells[0].SetBounds(tree.Box(inside));
        tree.cells[0].SetSubtreeEntryCount(2u);
    } else {
        tree.Add(all);
    }
    if (loose) {
        for (GmMeshOctreeCell &cell : tree.cells) {
            if (!cell.ContainsTriangle()) {
                GmBoxAligned box = cell.Bounds();
                box.halfExtents = ToGame(FromGame(box.halfExtents) + Vector{1.0, 1.0, 1.0});
                cell.SetBounds(box);
            }
        }
    }
    const std::vector<GmMeshOctreeCell> cells = tree.cells;
    if (!made.mesh->SetGeometry(vertices, triangles, tree.cells, GmSurfMesh::PlaneSource::Archived)) {
        return {};
    }
    // The engine makes a tree itself when it does not accept these boxes.
    made.ownTree = made.mesh->OctreeCellCount() == cells.size();
    for (u32 index = 0u; made.ownTree && index < cells.size(); ++index) {
        const GmBoxAligned &box = made.mesh->OctreeCell(index).Bounds();
        made.ownTree = std::memcmp(&box, &cells[index].Bounds(), sizeof(box)) == 0;
    }
    if (random.OneIn(6u)) {
        // TMUnlimiter's scaled blocks, whose boxes stick out more or less.
        made.mesh = made.mesh->CloneScaled(ToGame(Vector{
                random.Magnitude(0.2, 5.0), random.Magnitude(0.2, 5.0), random.Magnitude(0.2, 5.0)}));
    }
    return made;
}

// ---- The map -----------------------------------------------------------------

struct Piece {
    Triangle triangle;  // where it stands
    GmMat3 turn;        // of its mesh
};

struct Map {
    std::vector<Piece> pieces;
    Body body;
    std::uint32_t meshes = 0u;
    std::uint32_t ownTrees = 0u;
};

bool MakeMap(Random &random, Map &map, bool loose) {
    constexpr double Ranges[] = {0.0, 64.0, 1024.0, 1024.0, 4096.0, 3e4, 3e5, 3e6};
    const double range = Ranges[random.Below(8u)];
    const double size = random.Magnitude(2.0, 40.0);
    Vector origin = RandomVector(random, range, std::min(range, 300.0), range);
    if (random.OneIn(2u)) {
        for (double &value : origin) {
            value = std::nearbyint(value / 32.0) * 32.0;
        }
    }
    const std::uint32_t turnKind = random.OneIn(2u) ? 1u : random.Below(4u);
    auto root = std::make_unique<CPlugTree>();
    // (the reference cannot divide several surfaces that far out)
    const std::uint32_t count = range > 1e6 ? 1u : random.OneIn(4u) ? 1u : 2u + random.Below(9u);
    for (std::uint32_t number = 0u; number < count; ++number) {
        MadeMesh made = MakeMesh(random, size, loose);
        if (made.mesh == nullptr) {
            return false;
        }
        ++map.meshes;
        map.ownTrees += made.ownTree ? 1u : 0u;
        GmIso4 location;
        location.rotation = RandomTurn(random, turnKind);
        // Side by side, so that boxes around several end at the same places.
        location.translation = ToGame(origin + Vector{size * random.Below(4u), size * 0.5 * random.Below(2u),
                                                      size * random.Below(4u)});
        for (u32 index = 0u; index < made.mesh->TriangleCount(); ++index) {
            Piece piece;
            piece.turn = location.rotation;
            for (std::size_t corner = 0u; corner < 3u; ++corner) {
                piece.triangle[corner] =
                        Turned(location.rotation,
                               FromGame(made.mesh->Vertex(made.mesh->Triangle(index).vertexIndex[corner]))) +
                        FromGame(location.translation);
            }
            map.pieces.push_back(piece);
        }
        CMwNodRef<CPlugSurfaceGeom> geom(new CPlugSurfaceGeom());
        geom->SetGmSurf(std::move(made.mesh));
        geom->ComputeBoundingBox();
        CMwNodRef<CPlugSurface> surface(new CPlugSurface());
        surface->SetGeometry(geom);
        surface->SetMaterialCount(4u);
        for (u32 material = 0u; material < 4u; ++material) {
            surface->SetMaterialAt(material, &Material(material));
        }
        auto tree = std::make_unique<CPlugTree>();
        tree->SetSurface(surface);
        tree->SetCollisionEnabled(true);
        tree->SetUseLocation(1);
        tree->SetLocation(location);
        root->AddOwnedChild(std::move(tree));
    }
    map.body.Take(std::move(root), CHmsItem::ECollisionGroup_Static);
    GmIso4 location;
    location.rotation = NoTurn();
    location.translation = {0.0f, 0.0f, 0.0f};
    map.body.corpus.SetLocation(location);
    return true;
}

// ---- Where the car goes ------------------------------------------------------

// A shape touches what of a triangle lies farthest out along an axis of its mesh
// or of the map, about as deep as boxes stick out.
GmIso4 TouchingPlace(Random &random, const Map &map, const Car &car) {
    GmIso4 place;
    place.rotation = RandomTurn(random, random.Below(4u));
    place.translation = {0.0f, 0.0f, 0.0f};
    const Shape &shape = car.shapes[random.Below(static_cast<std::uint32_t>(car.shapes.size()))];
    GmIso4 within = shape.tree->LocalIso();
    if (shape.around != nullptr) {
        within.Mult(shape.around->LocalIso());
    }
    within.Mult(place);
    const Piece &piece = map.pieces[random.Below(static_cast<std::uint32_t>(map.pieces.size()))];
    const GmMat3 frame = random.OneIn(4u) ? NoTurn() : piece.turn;
    const std::uint32_t axis = random.OneIn(2u) ? 1u : random.Below(3u);
    Vector outward = FromGame(axis == 0u ? frame.basisX : axis == 1u ? frame.basisY : frame.basisZ);
    if (random.OneIn(axis == 1u ? 4u : 2u)) {
        outward = outward * -1.0;
    }
    // Any mixture of the corners that lie farthest out.
    double farthest = -1e300;
    for (const Vector &corner : piece.triangle) {
        farthest = std::max(farthest, Dot(corner, outward));
    }
    Vector point{};
    double weights = 0.0;
    const double slack = 1e-6 * (1.0 + std::fabs(farthest));
    const std::uint32_t only = random.Below(6u);
    for (std::size_t corner = 0u; corner < 3u; ++corner) {
        if (Dot(piece.triangle[corner], outward) >= farthest - slack) {
            const double weight = only == corner ? 1e6 : random.Between(1e-3, 1.0);
            point = point + piece.triangle[corner] * weight;
            weights += weight;
        }
    }
    point = point * (1.0 / weights);
    // The shape's own farthest point the other way.
    const std::array<Vector, 3u> axes = {FromGame(within.rotation.basisX) * shape.radii[0],
                                         FromGame(within.rotation.basisY) * shape.radii[1],
                                         FromGame(within.rotation.basisZ) * shape.radii[2]};
    const Vector along{Dot(axes[0], outward), Dot(axes[1], outward), Dot(axes[2], outward)};
    const double reach = std::sqrt(Dot(along, along));
    Vector rest = (axes[0] * along[0] + axes[1] * along[1] + axes[2] * along[2]) * (1.0 / reach);
    // Far out the last digit of a place is more than a box sticks out.
    const double most = std::max({std::fabs(point[0]), std::fabs(point[1]), std::fabs(point[2])});
    const double digit = most * std::numeric_limits<float>::epsilon();
    const std::uint32_t how = random.Below(10u);
    const double depth = how == 0u ? 0.0
            : how >= 8u ? random.Between(-1.0, 4.0) * digit
            : how == 1u ? -random.Magnitude(1e-7, 1e-3)
            : how < 5u ? random.Between(0.0, 1.2) * MostLeftOut
                       : random.Magnitude(1e-6, 8e-3);
    Vector middle = point + rest - outward * depth;
    if (random.OneIn(4u)) {
        // Beside it, by less than the shape's round allows for the same depth.
        middle = middle + RandomVector(random, 1.0, 1.0, 1.0) * (0.3 * std::sqrt(std::fabs(depth) * reach));
    }
    place.translation = ToGame(middle - FromGame(within.translation));
    for (float GmVec3::*part : {&GmVec3::x, &GmVec3::y, &GmVec3::z}) {
        float &value = place.translation.*part;
        for (std::uint32_t steps = random.Below(3u); steps > 0u; --steps) {
            value = std::nextafter(value, random.OneIn(2u) ? -std::numeric_limits<float>::infinity()
                                                           : std::numeric_limits<float>::infinity());
        }
    }
    return place;
}

// ---- Comparing ---------------------------------------------------------------

bool SameBits(const GmVec3 &a, const GmVec3 &b) {
    const auto same = [](float x, float y) {
        return std::memcmp(&x, &y, sizeof(x)) == 0 || (std::isnan(x) && std::isnan(y));
    };
    return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z);
}

bool SameContacts(const CHmsCollisionBuffer &a, const CHmsCollisionBuffer &b) {
    if (a.PhysicalCollisionCount() != b.PhysicalCollisionCount()) {
        return false;
    }
    for (u32 index = 0u; index < a.PhysicalCollisionCount(); ++index) {
        const SHmsPhysicalCollision &x = *a.PhysicalCollisionAtOrNull(index);
        const SHmsPhysicalCollision &y = *b.PhysicalCollisionAtOrNull(index);
        if (!SameBits(x.separation, y.separation) || !SameBits(x.impulseNormal, y.impulseNormal) ||
            !SameBits(x.contactPoint, y.contactPoint) || !SameBits(x.extraNegated, y.extraNegated) ||
            x.localMaterialA.Index() != y.localMaterialA.Index() ||
            x.localMaterialB.Index() != y.localMaterialB.Index() || x.materialA != y.materialA ||
            x.materialB != y.materialB || x.sphereMergePrimary != y.sphereMergePrimary ||
            x.TreeA() != y.TreeA() || x.TreeB() != y.TreeB() || x.CorpusA() != y.CorpusA() ||
            x.CorpusB() != y.CorpusB() || &x.CollisionGroupPair() != &y.CollisionGroupPair()) {
            return false;
        }
    }
    return true;
}

enum Path : std::uint32_t { Native, Cached, Tick, Paths };
constexpr const char *PathNames[Paths] = {"native", "cached", "tick"};

struct Totals {
    std::uint64_t places[CarKinds] = {};
    std::uint64_t touching[CarKinds] = {};
    std::uint64_t stopped[CarKinds] = {};       // only a box around a triangle's keeps a contact away
    std::uint64_t compared[CarKinds][Paths] = {};
    std::uint64_t more[CarKinds][Paths] = {};   // contacts that the reference does not have
    std::uint64_t fewer[CarKinds][Paths] = {};
    std::uint64_t other[CarKinds][Paths] = {};  // as many, but not the same
    std::uint64_t meshes = 0u;
    std::uint64_t ownTrees = 0u;
    std::uint64_t told = 0u;

    std::uint64_t Different() const {
        std::uint64_t sum = 0u;
        for (std::uint32_t kind = 0u; kind < CarKinds; ++kind) {
            for (std::uint32_t path = 0u; path < Paths; ++path) {
                sum += more[kind][path] + fewer[kind][path] + other[kind][path];
            }
        }
        return sum;
    }
};

#if FV_HAS_CAR_TICK
// (one version of the engine asks for the car's speed, too)
template <typename CarTick>
auto Plan(CarTick &tick, Zone &zone, CHmsCorpus &car,
          const OptimizedCpuStaticSurfaceTransformCache &cache, int)
        -> decltype(tick.Plan(zone, car, cache, 400.0f, false)) {
    return tick.Plan(zone, car, cache, 400.0f, false);
}
template <typename CarTick>
bool Plan(CarTick &tick, Zone &zone, CHmsCorpus &car,
          const OptimizedCpuStaticSurfaceTransformCache &cache, long) {
    return tick.Plan(zone, car, cache, false);
}
#endif

bool RunScene(std::uint64_t seed, Totals &totals) {
    Random random(seed);
    Map map;
    Map looseMap;
    Car car;
    Random again = random;
    if (!MakeMap(random, map, false) || !MakeMap(again, looseMap, true)) {
        std::cerr << "seed " << seed << ": no map\n";
        return false;
    }
    totals.meshes += map.meshes;
    totals.ownTrees += map.ownTrees;
    MakeCar(random, static_cast<CarKind>(random.Below(CarKinds)), car);
    CHmsDyna dyna;
    CHmsCorpus &corpus = car.body.corpus;
    corpus.SetDynamics(&dyna);
    Zone zone(0u, nullptr);
    zone.AddCorpus(&map.body.corpus);
    zone.AddCorpus(&corpus);
    zone.UpdateStaticCollisionTrees();
    CPlugTree &tree = *corpus.CollisionTree();
    Zone looseZone(1u, nullptr);
    Body looseCar;
    looseCar.solid = car.body.solid;
    looseCar.item = car.body.item;
    looseCar.corpus.SetItem(looseCar.item);
    looseZone.AddCorpus(&looseMap.body.corpus);
    looseZone.AddCorpus(&looseCar.corpus);
    looseZone.UpdateStaticCollisionTrees();
    OptimizedCpuStaticSurfaceTransformCache cache;
    if (!cache.TryRebuild(zone) || !cache.CertifyForAdvance(zone, &tree)) {
        std::cerr << "seed " << seed << ": the optimized engine did not take the map\n";
        return false;
    }
#if FV_HAS_CAR_TICK
    forevervalidator::simulation::OptimizedCpuVehicleCollisionBoundsPlan bounds;
    bounds.Build(tree);
#endif
    const auto compare = [&](Path path, const CHmsCollisionBuffer &expected, int number, auto &&detect) {
        CHmsCollisionBuffer found;
        std::feraiseexcept(FE_INEXACT);  // as in a race
        detect(found);
        ++totals.compared[car.kind][path];
        if (SameContacts(expected, found)) {
            return;
        }
        const u32 want = expected.PhysicalCollisionCount();
        const u32 have = found.PhysicalCollisionCount();
        ++(have > want ? totals.more : have < want ? totals.fewer : totals.other)[car.kind][path];
        if (++totals.told <= 20u) {
            std::cerr << "seed " << seed << " place " << number << " (" << PathNames[path] << ", "
                      << CarNames[car.kind] << "): " << want << " contacts in the reference, " << have
                      << " here\n";
        }
    };
    for (int number = 0; number < PlacesPerScene; ++number) {
        const bool inTick = FV_HAS_CAR_TICK != 0 && number % 4 >= 2;
        const GmIso4 place = TouchingPlace(random, map, car);
        std::vector<GmIso4> steps{place};
        if (random.OneIn(2u)) {
            // It comes from beside, as a car does, for what the engine keeps
            // from one step to the next.
            const Vector speed = RandomVector(random, 0.4, 0.02, 0.4) * random.Magnitude(0.05, 1.0);
            for (std::uint32_t left = 1u + random.Below(5u), at = 1u; at <= left; ++at) {
                GmIso4 before = place;
                before.translation = ToGame(FromGame(place.translation) - speed * at);
                steps.insert(steps.begin(), before);
            }
        }
#if FV_HAS_CAR_TICK
        OptimizedCpuCarTick &tick = cache.CarTick();
        if (inTick) {
            corpus.SetLocation(steps.front());
            dyna.SetLinearSpeed({20.0f, 0.0f, 0.0f});
            dyna.CurrentState().rotation = steps.front().rotation;
            dyna.CurrentState().position = steps.front().translation;
            tree.UpdateBoundingBox(0);
            zone.PrepareCollisions();
            tick.Begin(&bounds);
            if (!Plan(tick, zone, corpus, cache, 0)) {
                tick.End();
            }
        }
#endif
        for (const GmIso4 &step : steps) {
            corpus.SetLocation(step);
            dyna.CurrentState().rotation = step.rotation;
            dyna.CurrentState().position = step.translation;
            CHmsCollisionBuffer expected;
            std::feraiseexcept(FE_INEXACT);
            zone.DetectCollisionsCorpus(expected, &corpus);
            ++totals.places[car.kind];
            totals.touching[car.kind] += expected.PhysicalCollisionCount() != 0u ? 1u : 0u;
            looseCar.corpus.SetLocation(step);
            CHmsCollisionBuffer loose;
            looseZone.DetectCollisionsCorpus(loose, &looseCar.corpus);
            totals.stopped[car.kind] +=
                    loose.PhysicalCollisionCount() != expected.PhysicalCollisionCount() ? 1u : 0u;
#if FV_HAS_CAR_TICK
            if (inTick) {
                bounds.RefreshRuntimeCertified();
            }
#endif
            compare(inTick ? Tick : Native, expected, number, [&](CHmsCollisionBuffer &found) {
                zone.DetectCollisionsCorpusOptimizedCpuNativeBinary32Cached(found, &corpus, cache);
            });
            if (!inTick) {
                compare(Cached, expected, number, [&](CHmsCollisionBuffer &found) {
                    zone.DetectCollisionsCorpusOptimizedCpuCached(found, &corpus, cache);
                });
            }
        }
#if FV_HAS_CAR_TICK
        if (inTick) {
            tick.End();
        }
#endif
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    const std::uint64_t first = argc == 3 ? std::strtoull(argv[1], nullptr, 10) : 1u;
    const std::uint64_t scenes = argc == 3 ? std::strtoull(argv[2], nullptr, 10) : 400u;
    const tmnf::simulation::DeterministicExecutionScope scope;
    if (!scope.Established()) {
        std::cerr << "the floating-point environment could not be set\n";
        return 1;
    }
    Totals totals;
    bool complete = true;
    for (std::uint64_t number = 0u; number < scenes; ++number) {
        complete = RunScene(first + number, totals) && complete;
    }
    std::cout << "seeds " << first << " to " << first + scenes - 1u << ", " << totals.ownTrees << " of "
              << totals.meshes << " meshes with trees of the test's own\n";
    for (std::uint32_t kind = 0u; kind < CarKinds; ++kind) {
        std::cout << CarNames[kind] << ": " << totals.places[kind] << " places, " << totals.touching[kind]
                  << " with contacts, " << totals.stopped[kind]
                  << " where only a box around a triangle's keeps one away\n";
        for (std::uint32_t path = 0u; path < Paths; ++path) {
            if (totals.compared[kind][path] != 0u) {
                std::cout << "  " << PathNames[path] << ": " << totals.compared[kind][path] << " compared, "
                          << totals.more[kind][path] << " with contacts too many, "
                          << totals.fewer[kind][path] << " with contacts missing, "
                          << totals.other[kind][path] << " with other ones\n";
            }
        }
    }
    std::cout << totals.Different() << " differences\n";
    return complete && totals.Different() == 0u ? 0 : 1;
}
