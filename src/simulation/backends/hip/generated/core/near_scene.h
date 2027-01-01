// Generated from src/simulation/backends/cuda/core/near_scene.h by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The still scene for the search core: wide trees over the surfaces and over each mesh's triangles, made on the host when a session starts.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <vector>
#include "simulation/backends/hip/generated/hip_scene_storage.h"
#include "simulation/backends/hip/generated/hip_static_configuration.h"
#include "engine/scene/tmunlimiter_motion.h"
#if !defined(__HIPCC__) && !defined(__HIPCC__) && !defined(__host__)
#define __host__
#define __device__
#endif
namespace nearlist {
using namespace forevervalidator::simulation;
// The wide core (hip_search_core_wide.cu) drives any car, the other one the Stadium car's shapes alone: eight ellipsoids in the body's own space.
#if defined(FOREVERVALIDATOR_CORE_WIDE)
constexpr bool AnyCar = true;
#else
constexpr bool AnyCar = false;
#endif
constexpr std::uint32_t NoNode = 0xffffffffu, LeafBit = 0x80000000u, NoSurface = 0x07ffffffu, SiteShift = 27u;   // (a region's number, below 32, above a surface's)
// Eight boxes. child: a node; in a mesh's tree LeafBit | a Piece's number, counted from where the nodes begin, too; under the surfaces' tree the root of a mesh, whose surface is in 'surface'.
struct alignas(16) Node { float lowX[8], highX[8], lowY[8], highY[8], lowZ[8], highZ[8]; std::uint32_t child[8]; std::uint32_t surface[8]; };
static_assert(sizeof(Node) == 256u);
// What the sieve wants of a triangle, or of two in one plane (PairUp), in the mesh's space: the corners 0, 1, 2 and 0, 2, 3 (of one alone the last is the first), the cells of both (second: NoNode for none), and what does not change with the
// place, two numbers in a word (upper halves of floats, rounded up): thin: how far the triangle's normal turns by rounding, by its far end, and by its corners; bends: how far the second one's normal is from the first one's, and the mesh's own from both.
// They are among the nodes, four in the place of one, behind the tree that they belong to.
struct alignas(16) Piece { GmVec3 corners[4]; std::uint32_t cell, second, thin, bends; };
static_assert(sizeof(Piece) == 64u);
// A shape of the car in the car's space. A wheel's height comes from the candidate.
struct Shape { float center[3], perRadius[3], radius[3], half[3], low[3], high[3], perLeast, axis[9], support[6]; std::uint32_t wheel, material; float rows[4]; std::uint32_t nose; };  // support: the ellipsoid's reach along n, squared: xx yy zz xy yz zx; rows, nose: of one of Car::plain, near_exact.cuh
// The shapes for the sieve: the four wheels in the wheels' order, then the others.
// boxes: their upper and lower sides in levels (Level), a byte a shape with its highest bit set, the wheels' word and the others': x upper, x lower, z upper, z lower; tall: the others' y, upper, lower.
// levels: scale and begin of the upward count, over where the shapes' upper sides are, and of the downward one, over the lower sides, for x, z, the others' y and the height of a wheel (whose half is in the begins). wheel: the wheels' support across and around the axis; support: the others', xx yy zz yz.
struct alignas(16) Hot { float x[8], z[8]; std::uint32_t boxes[8]; float levels[4][4], support[4][4], wheel[2]; std::uint32_t tall[2]; float y[8], unit[8][4], least[8]; std::uint32_t shape[8]; float begin; float sieve[8][4], widest[8]; };  // sieve: the support of all eight, xx yy zz yz; widest: the largest radius; begin: of the wheels' own heights; unit: into a space where the ellipsoid is the unit sphere, turned as is shortest: (x * 0, y * 1 + z * 2, z * 3); least: 1 / the least radius
// A place as one of 127 levels, never falling where the place rises (scale below 0: never rising); not a number: 0.
constexpr float MostLevel = 126.0f;
__host__ __device__ inline std::uint32_t LevelOf(float place, float scale, float begin) { const float at = fmaf(place, scale, begin); return static_cast<std::uint32_t>(fmaf(at > 0.0f ? (at < 1.0f ? at : 1.0f) : 0.0f, MostLevel, 8388608.0f) - 8388608.0f); }
struct Car { Hot hot; Shape shape[8]; float low[3], high[3];  /* of all shapes but the wheels' heights */ float wheelHalf; float reach, flatness; std::uint32_t plain; };   // plain: a bit for each of Hot's, whether near_exact.cuh knows its way in the car: an ellipsoid only pitched, or the nose, which stands on its end
// What the shapes of other cars have besides: spheres (a bit each), and shapes that hang on another one, whose places are put together from the
// first one down, in floats, each time. parents: up to four of them, the first one lowest, a number + 1 in each byte.
// curves: MakeDrive's, which of them are looked up in the general way: 1 what steering costs, 2 what a touch from the side costs, 4 the turn in the air. configuration: on the card, with all of its tables.
struct AnyShapes { std::uint32_t spheres, parents[8]; GmIso4 local[8]; std::uint32_t curves; const void *configuration; };
// Where race clips give the car other shapes: the car of each of its sets of numbers.
struct Kind { Car car; AnyShapes any; };
struct Ground;
// Whether the narrow core asks the map table (0: every car goes the way through the lists).
#if !defined(FOREVERVALIDATOR_CORE_MAP)
#define FOREVERVALIDATOR_CORE_MAP 1
#endif
// The map table: which triangles a wheel can touch whose center is in a cell of the world, and which flat pieces the car's body can reach from a cell of its middle. bricks null: there is none.
#ifndef TABLE_WHEEL_BITS
#define TABLE_WHEEL_BITS 4u   // (3u: cells of half a meter, for cards with little memory)
#endif
// Whether a surface stands straight (near_exact.cuh): the ways into the mesh and out of it turn by quarters about the height, to the bit, and are each other's inverse. 0: no; else 8, 1 and 2 where x and z of the mesh have the other sign, 4 at an odd quarter.
inline std::uint32_t StandsStraight(const HipSceneSurfacePlace &place) {
    const GmMat3 &m = place.worldToLocal.rotation, &w = place.localToWorld.rotation;
    const float in[9] = {m.basisX.x, m.basisX.y, m.basisX.z, m.basisY.x, m.basisY.y, m.basisY.z, m.basisZ.x, m.basisZ.y, m.basisZ.z}, out[9] = {w.basisX.x, w.basisY.x, w.basisZ.x, w.basisX.y, w.basisY.y, w.basisZ.y, w.basisX.z, w.basisY.z, w.basisZ.z};
    for (int k = 0; k < 9; ++k) if (in[k] != out[k] || !(in[k] == 0.0f || std::fabs(in[k]) == 1.0f)) return 0u;
    if (in[4] != 1.0f || in[1] != 0.0f || in[3] != 0.0f || in[5] != 0.0f || in[7] != 0.0f) return 0u;
    const bool odd = in[0] == 0.0f;
    const float x = odd ? in[6] : in[0], z = odd ? in[2] : in[8];
    if (x == 0.0f || z == 0.0f || (odd ? in[8] : in[2]) != 0.0f || (odd ? 0.0f : in[6]) != 0.0f) return 0u;
    const GmVec3 &at = place.localToWorld.translation, &back = place.worldToLocal.translation;
    if (back.x != -x * (odd ? at.z : at.x) || back.y != -at.y || back.z != -z * (odd ? at.x : at.z)) return 0u;
    return 8u | (x < 0.0f ? 1u : 0u) | (z < 0.0f ? 2u : 0u) | (odd ? 4u : 0u);
}
// (places, leaves, materials: where these sections of the packed scene are; asked of its header they would cost every round of the exact collision a wait.)
constexpr std::uint32_t TooMany = 255u, WheelBits = TABLE_WHEEL_BITS, BodyBits = 2u, WheelCells = 1u << 3u * WheelBits, BodyCells = 1u << 3u * BodyBits, MostWheelNames = 253u, Split = 254u, MostBodyPieces = 2032u, WantedMost = 4095u;
// (Split: a wheel's cell of a crowded block whose list is long: no list, but where the words of its eight halves begin, x | y << 1 | z << 2, each as a cell's)
constexpr std::uint32_t KidBit = 1u << 23u, NoPiece = 0xffffffffu;   // (in a body's list: KidBit | the number of an eight, whose pieces or eights are in the box beside it, MapFillPlan::Crowd; NoPiece: as the host sends it)
constexpr float BlockSize = 4.0f, BodyRoom = 0.02f, HalfSteps = 25.0f, TurnLeast = 1.0f / 512.0f;
struct alignas(8) Named { std::uint32_t surface, cell; };
// All that near_exact.cuh wants of a triangle whose surface stands straight, by the same number as 'named': its corners in the mesh's space with the surface's signs (TurnedSign), where the mesh's zero is, the surface's box. Its own box is that of its corners, to the bit (else StandsStraight's bits are 0: the general way reads the box itself).
// what: StandsStraight's | the material << 8 | 1 << 16 a trigger's; record: Touch::record.
struct alignas(16) MapFace { float corner0[3]; std::uint32_t what; float corner1[3]; std::uint32_t record; float corner2[3]; std::uint32_t surface; float at[3]; std::uint32_t actor; float center[3], half[3]; std::uint32_t cell, unused; };
static_assert(sizeof(MapFace) == 96u);
inline std::vector<MapFace> MakeFaces(const void *packed, const std::vector<std::uint32_t> &order, const std::vector<Named> &named) {
    const auto &h = *static_cast<const HipPackedSceneHeader *>(packed); const auto *const base = static_cast<const char *>(packed);
    const auto *surfaces = reinterpret_cast<const HipSceneSurface *>(base + h.surfaces.offset); const auto *places = reinterpret_cast<const HipSceneSurfacePlace *>(base + h.surfacePlaces.offset);
    const auto *leaves = reinterpret_cast<const HipSceneMeshLeaf *>(base + h.meshLeaves.offset); const auto *materials = reinterpret_cast<const std::uint32_t *>(base + h.materials.offset);
    std::vector<MapFace> out(named.size());
    for (std::size_t i = 0u; i < named.size(); ++i) {
        MapFace &f = out[i]; std::memset(static_cast<void *>(&f), 0, sizeof f);
        if (named[i].surface == NoSurface) continue;   // (nobody asks for it)
        const auto &p = places[named[i].surface]; const auto &s = surfaces[named[i].surface]; const auto &leaf = leaves[named[i].cell]; bool boxed = true;
        for (int k = 0; k < 3; ++k) {
            const float a = (&leaf.vertices[0].x)[k], b = (&leaf.vertices[1].x)[k], c = (&leaf.vertices[2].x)[k], low = std::fmin(a, std::fmin(b, c)), high = std::fmax(a, std::fmax(b, c));
            boxed = boxed && (&leaf.bounds.center.x)[k] == (low + high) * 0.5f && (&leaf.bounds.halfExtents.x)[k] == (high - low) * 0.5f;
        }
        const std::uint32_t straight = boxed ? StandsStraight(p) : 0u, local = static_cast<std::uint16_t>(leaf.material);
        const auto put = [](float (&to)[3], const GmVec3 &v, std::uint32_t signs) { const float from[3] = {v.x, v.y, v.z}; std::uint32_t w[3]; std::memcpy(w, from, 12u); w[0] ^= signs << 31u; w[2] ^= signs >> 1u << 31u; std::memcpy(to, w, 12u); };
        put(f.corner0, leaf.vertices[0], straight & 3u); put(f.corner1, leaf.vertices[1], straight & 3u); put(f.corner2, leaf.vertices[2], straight & 3u);
        put(f.at, p.localToWorld.translation, 0u); put(f.center, p.worldBounds.center, 0u); put(f.half, p.worldBounds.halfExtents, 0u);
        const std::uint32_t material = local < s.materialCount ? materials[s.firstMaterial + local] : static_cast<std::uint32_t>(EPlugSurfaceMaterialId_Concrete);
        f.what = (material < 256u ? straight : 0u) | (material & 255u) << 8u | (p.contactRank >> 29u == 0u ? 1u << 16u : 0u);
        f.record = order[named[i].surface] + named[i].cell; f.surface = named[i].surface; f.actor = p.actorIndex; f.cell = named[i].cell;
    }
    return out;
}
// A flat piece of the map, a triangle or two: n, n . point; its box in the world: the middle and half its size, 9 bits an axis in steps of 1/HalfSteps of a meter (511: as large as may be), then two bits for how far the exact test can see its plane turned (TurnLeast, 16 times as much for each step), one for whether it has two triangles, and two for how much more room than a wheel the body needs for the plane, its flattest shape being flatter: 1 + 3 / 4 of them; the line between its two triangles (of one alone: its longest side), m and m . point,
// m in the piece's plane and away from the first triangle. n is as long as makes BodyRoom the right allowance for the plane, down to 0; m is 0 where the line is less sure than BodyRoom. Its triangles are named[piece * 2] and the next one.
struct alignas(16) FlatPiece { float plane[4], middle[3]; std::uint32_t half; float side[4]; };
// The box of a piece of a body's list, for a first look at eight at a time: from the block's corner less BoxAside, in steps, x | y << 10 | z << 20, the lower side rounded down, the upper one up, with the highest bit of each ten set (BoxHigh).
struct alignas(8) PieceBox { std::uint32_t low, high; };
constexpr float BoxAside = 6.0f, StepsAMeter = 32.0f;
constexpr std::uint32_t BoxHigh = 1u << 9u | 1u << 19u | 1u << 29u;
// A cell of the body's: two planes, n and n . point; a car whose body is wholly before one of them (BodyRoom counted) can touch nothing that is behind it. The list is in four parts of whole eights: what only the first plane has behind it, what none has, what only the second has, what both have.
// all: how many eights << 24 | from where on, in eights; parts: the lengths of the first three, 8 bits each. No plane is known: it is (0 0 0 1), and nothing is before it.
struct alignas(16) BodyCell { float floor[2][4]; std::uint32_t all, parts, unused[2]; };
struct MapTable {
    std::uint32_t *bricks, *wanted;   // (which block is where: 0 nobody asked for it, 1 it is asked for; what is asked for: how many, then their places in 'bricks')
    const std::uint32_t *wheelCells; const BodyCell *bodyCells; const Named *named; const FlatPiece *pieces; const MapFace *faces; const std::uint32_t *lists, *bodyLists; const PieceBox *boxes;   // (a cell's word: how many << 24 | from where on, or, of a single wheel's piece, itself; a list: pieces, the wheels' counted in fours, the body's in eights with their boxes beside them; the last ones filled up with a piece that nothing meets. The first four of 'lists' are such ones)
    float origin[3]; std::uint32_t size[3];   // (size: in blocks)
    float middle[3];            // (in the car: the point whose cell the body asks)
};
// Where a wheel's cell is in its block: the 32 of a cache line are 4 by 2 by 4 of them, the lines of a layer beside each other.
__host__ __device__ __forceinline__ std::uint32_t CellOf(std::uint32_t x, std::uint32_t y, std::uint32_t z) { return (x & 3u) | (z & 3u) << 2u | (y & 1u) << 4u | (x >> 2u) << 5u | (z >> 2u) << (WheelBits + 3u) | (y >> 1u) << (2u * WheelBits + 1u); }
struct Scene { const Node *nodes; const std::uint32_t *order; const Ground *ground; std::uint32_t root; const HipSceneSurfacePlace *places; const HipSceneMeshLeaf *leaves; const std::uint32_t *materials; };
inline Scene SceneOf(const Node *nodes, const std::uint32_t *order, const Ground *ground, std::uint32_t root, const void *packed, const void *there) {   // (packed: on the host; there: where the kernel reads it)
    const auto &h = *static_cast<const HipPackedSceneHeader *>(packed); const auto *const at = static_cast<const char *>(there);
    return {nodes, order, ground, root, reinterpret_cast<const HipSceneSurfacePlace *>(at + h.surfacePlaces.offset), reinterpret_cast<const HipSceneMeshLeaf *>(at + h.meshLeaves.offset), reinterpret_cast<const std::uint32_t *>(at + h.materials.offset)};
}
// All places that some surfaces of moving blocks go through.
struct alignas(16) MoverBox { float center[3], half[3], unused[2]; };
// (movers: what moves is not in the tree. A car that comes near any of these boxes is not the core's)
// The boxes of the moving blocks, in the order of Built::movers: first over all of their ways, then as they are at each of these clocks (count 0: not known).
struct MoverRows { std::vector<MoverBox> boxes; std::uint32_t firstMs = 0u, stepMs = 1u, count = 0u; };
// A surface of a block that moves: where its mesh's cells are, and the box (MoverRows) that it is in; those of a box one after the other.
struct alignas(16) MovedSurface { std::uint32_t surface, firstCell, cellCount, box; };   // (box: with MovedTrigger, where it is one)
constexpr std::uint32_t MovedTrigger = 0x80000000u;
// For cars near them: the boxes, the surfaces, and where each surface is at each clock that has a row (a row of all surfaces after the other).
struct Moved { const MoverBox *boxes; const MovedSurface *surfaces; const HipSceneSurfacePlace *places; std::uint32_t boxCount, surfaceCount, firstMs, stepMs, rows; float reach; };
struct Built { std::vector<Node> nodes; std::vector<std::uint32_t> order; std::vector<std::uint32_t> ground; std::uint32_t root = NoNode; bool good = true; const char *why = ""; std::vector<MoverBox> movers; std::vector<std::vector<std::uint32_t>> moverSurfaces; };

struct Item { float low[3], high[3]; std::uint32_t child, surface; };
inline std::uint32_t Build(std::vector<Item> &items, std::size_t from, std::size_t to, std::vector<Node> &nodes) {
    // up to eight parts, always the one with the most in it is halved along its centers' longest side
    struct Part { std::size_t from, to; };
    std::vector<Part> parts{{from, to}};
    while (parts.size() < 8u) {
        std::size_t most = 0u;
        for (std::size_t i = 1u; i < parts.size(); ++i) if (parts[i].to - parts[i].from > parts[most].to - parts[most].from) most = i;
        Part p = parts[most];
        if (p.to - p.from < 2u) break;
        float low[3], high[3];
        for (int a = 0; a < 3; ++a) { low[a] = 1e30f; high[a] = -1e30f; }
        for (std::size_t i = p.from; i < p.to; ++i) for (int a = 0; a < 3; ++a) { const float c = items[i].low[a] + items[i].high[a]; low[a] = std::min(low[a], c); high[a] = std::max(high[a], c); }
        int axis = 0;
        for (int a = 1; a < 3; ++a) if (high[a] - low[a] > high[axis] - low[axis]) axis = a;
        const std::size_t middle = (p.from + p.to) / 2u;
        std::nth_element(items.begin() + p.from, items.begin() + middle, items.begin() + p.to, [axis](const Item &l, const Item &r) {
            const float a = l.low[axis] + l.high[axis], b = r.low[axis] + r.high[axis]; return a != b ? a < b : (l.child != r.child ? l.child < r.child : l.surface < r.surface); });
        parts[most] = {p.from, middle}; parts.push_back({middle, p.to});
    }
    const std::uint32_t at = static_cast<std::uint32_t>(nodes.size());
    nodes.emplace_back();
    Node node;
    for (int k = 0; k < 8; ++k) {
        float *f[6] = {node.lowX, node.lowY, node.lowZ, node.highX, node.highY, node.highZ};
        float low[3] = {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()}, high[3] = {-low[0], -low[0], -low[0]};
        node.child[k] = NoNode; node.surface[k] = NoSurface;
        if (k < static_cast<int>(parts.size()) && parts[k].to > parts[k].from) {
            for (std::size_t i = parts[k].from; i < parts[k].to; ++i) for (int a = 0; a < 3; ++a) { low[a] = std::min(low[a], items[i].low[a]); high[a] = std::max(high[a], items[i].high[a]); }
            if (parts[k].to - parts[k].from == 1u) { node.child[k] = items[parts[k].from].child; node.surface[k] = items[parts[k].from].surface; }
            else node.child[k] = Build(items, parts[k].from, parts[k].to, nodes);
        }
        for (int a = 0; a < 3; ++a) { f[a][k] = low[a]; f[3 + a][k] = high[a]; }
    }
    nodes[at] = node;
    return at;
}
inline Piece MakePiece(const HipSceneMeshLeaf *leaves, const HipSceneMeshLeafNormal *normals, std::uint32_t normalCount, std::uint32_t cell, std::uint32_t partner) {
    const bool two = partner != NoNode;
    const std::uint32_t second = two ? partner & NoSurface : NoNode;
    Piece piece;
    double tilt = 0.0, sides = 0.0, unit[2][3] = {}, off = 0.0;
    const auto look = [&](const GmVec3 &p, const GmVec3 &q, const GmVec3 &r, double (&n)[3]) {
        const double a[3] = {double(q.x) - p.x, double(q.y) - p.y, double(q.z) - p.z}, b[3] = {double(r.x) - p.x, double(r.y) - p.y, double(r.z) - p.z};
        const double c[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}, size = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
        const double l = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), m = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
        const double per = size > 1.0e-12 ? 1.0 / size : 1.0e30;
        for (int k = 0; k < 3; ++k) n[k] = c[k] * per;
        tilt = std::max(tilt, l * m * per); sides = std::max(sides, 2.0 * (l + m) * per);
    };
    for (std::uint32_t half = 0u; half < (two ? 2u : 1u); ++half) {
        const std::uint32_t its = half == 0u ? cell : second;
        const GmVec3 *const v = leaves[its].vertices;
        const std::uint32_t begins = !two ? 0u : half == 0u ? ((partner >> 27u & 3u) + 1u) % 3u : partner >> 29u & 3u;
        if (half == 0u) { for (std::uint32_t k = 0u; k < 4u; ++k) piece.corners[k] = v[(begins + k) % 3u]; if (two) look(piece.corners[0], piece.corners[1], piece.corners[2], unit[0]); }
        else piece.corners[3] = v[(begins + 2u) % 3u];
        look(v[0], v[1], v[2], unit[half]);
        if (its < normalCount) { const GmVec3 &n = normals[its].normal; off = std::max(off, std::fabs(n.x - unit[half][0]) + std::fabs(n.y - unit[half][1]) + std::fabs(n.z - unit[half][2])); }
        else off = 1.0e30;
    }
    const double bend = two ? std::fabs(unit[0][0] - unit[1][0]) + std::fabs(unit[0][1] - unit[1][1]) + std::fabs(unit[0][2] - unit[1][2]) : 0.0;
    const auto halves = [](double a, double b) {   // (1.001: what the rotation's own rounding does to the lengths; 1.75: the root of 3, of a sum of parts after a rotation)
        std::uint32_t word = 0u;
        for (const double v : {a, b}) { const float f = v < 1.0e30 ? static_cast<float>(v) : 1.0e30f; std::uint32_t bits; std::memcpy(&bits, &f, 4u); word = word << 16u | (bits + 0xffffu) >> 16u; }
        return word;
    };
    piece.cell = cell; piece.second = second; piece.thin = halves(tilt * 1.001, sides * 1.001); piece.bends = halves(bend * 1.75 + (two ? 1.0e-6 : 0.0), off * 1.75 + 1.0e-6);
    return piece;
}
inline Item Boxed(const GmBoxAligned &b, std::uint32_t child, std::uint32_t surface) {
    Item r; const float *c = &b.center.x, *h = &b.halfExtents.x;
    for (int a = 0; a < 3; ++a) { r.low[a] = std::nextafterf(c[a] - h[a], -1e30f); r.high[a] = std::nextafterf(c[a] + h[a], 1e30f); }
    r.child = child; r.surface = surface; return r;
}
// Flat pieces: two triangles of a mesh with a common side, the same way round and in one plane. The sieve asks for both at once. partner, by cell: NoNode; Taken: the second one of a piece, which has no place of its own
// in the tree; else the second one's cell | i << 27 | j << 29: the first one's side from its corner i on is the second one's from its corner j on, the other way.
constexpr std::uint32_t Taken = 0xfffffffeu;
inline std::vector<std::uint32_t> PairUp(const HipSceneMeshLeaf *leaves, const HipSceneMeshCell *cells, std::uint32_t first, std::uint32_t count) {
    std::vector<std::uint32_t> partner(count, NoNode);
#ifndef NEAR_NO_PIECES
    struct Side { float at[6]; std::uint32_t cell, k; };
    struct Pair { double saves; std::uint32_t a, i, b, j; };
    std::vector<Side> sides;
    std::vector<double> normals(3u * std::size_t(count), 0.0);
    for (std::uint32_t c = 0u; c < count; ++c) if (cells[first + c].hasTriangle) {
        const GmVec3 *const v = leaves[first + c].vertices;
        const double a[3] = {double(v[1].x) - v[0].x, double(v[1].y) - v[0].y, double(v[1].z) - v[0].z}, b[3] = {double(v[2].x) - v[0].x, double(v[2].y) - v[0].y, double(v[2].z) - v[0].z};
        const double n[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}, size = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!(size > 1.0e-6)) continue;
        for (int x = 0; x < 3; ++x) normals[3u * c + x] = n[x] / size;
        for (std::uint32_t k = 0u; k < 3u; ++k) { const GmVec3 &p = v[k], &q = v[(k + 1u) % 3u]; sides.push_back({{p.x, p.y, p.z, q.x, q.y, q.z}, c, k}); }
    }
    const auto before = [](const Side &l, const Side &r) { return std::lexicographical_compare(l.at, l.at + 6, r.at, r.at + 6); };
    std::stable_sort(sides.begin(), sides.end(), before);
    // How often a car's box meets one: about by the volume of both together.
    const auto meets = [](const GmBoxAligned &l, const GmBoxAligned &r) {
        const auto along = [](float a, float ha, float b, float hb, double car) { return std::max(double(a) + ha, double(b) + hb) - std::min(double(a) - ha, double(b) - hb) + car; };
        return along(l.center.x, l.halfExtents.x, r.center.x, r.halfExtents.x, 3.0) * along(l.center.y, l.halfExtents.y, r.center.y, r.halfExtents.y, 1.5) * along(l.center.z, l.halfExtents.z, r.center.z, r.halfExtents.z, 3.0);
    };
    std::vector<Pair> pairs;
    for (const Side &side : sides) {
        const Side back = {{side.at[3], side.at[4], side.at[5], side.at[0], side.at[1], side.at[2]}, 0u, 0u};
        for (auto it = std::lower_bound(sides.begin(), sides.end(), back, before); it != sides.end() && !before(back, *it); ++it) {
            if (it->cell <= side.cell) continue;
            const double *const m = &normals[3u * side.cell], *const n = &normals[3u * it->cell];
            if (std::fabs(m[0] - n[0]) + std::fabs(m[1] - n[1]) + std::fabs(m[2] - n[2]) > 2.0e-5) continue;
            const GmBoxAligned &a = cells[first + side.cell].bounds, &b = cells[first + it->cell].bounds;
            const double saves = meets(a, a) + meets(b, b) - meets(a, b);
            if (saves > 0.0) pairs.push_back({saves, side.cell, side.k, it->cell, it->k});
        }
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](const Pair &l, const Pair &r) { return l.saves > r.saves; });
    for (const Pair &p : pairs) if (partner[p.a] == NoNode && partner[p.b] == NoNode) { partner[p.a] = (first + p.b) | p.i << 27u | p.j << 29u; partner[p.b] = Taken; }
#endif
    return partner;
}
// No more boxes than MostMovers: neighbours get one together.
constexpr std::size_t MostMovers = 64u;
inline MoverBox Together(const MoverBox &l, const MoverBox &r) {
    MoverBox to{};
    for (int a = 0; a < 3; ++a) {
        const float from = std::min(l.center[a] - l.half[a], r.center[a] - r.half[a]), end = std::max(l.center[a] + l.half[a], r.center[a] + r.half[a]);
        to.center[a] = 0.5f * (from + end); to.half[a] = 0.5f * (end - from) + 0.01f + 1.0e-6f * std::fabs(to.center[a]);
    }
    return to;
}
inline void MergeMovers(std::vector<MoverBox> &boxes, std::vector<std::vector<std::uint32_t>> &surfaces) {
    while (boxes.size() > MostMovers) {
        float low[3], high[3];
        for (int a = 0; a < 3; ++a) { low[a] = 1e30f; high[a] = -1e30f; for (const MoverBox &b : boxes) { low[a] = std::min(low[a], b.center[a]); high[a] = std::max(high[a], b.center[a]); } }
        const int along = high[0] - low[0] >= high[1] - low[1] ? (high[0] - low[0] >= high[2] - low[2] ? 0 : 2) : high[1] - low[1] >= high[2] - low[2] ? 1 : 2;
        std::vector<std::size_t> order(boxes.size());
        for (std::size_t i = 0u; i < order.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](std::size_t l, std::size_t r) { return boxes[l].center[along] < boxes[r].center[along]; });
        std::vector<MoverBox> fewer; std::vector<std::vector<std::uint32_t>> its;
        for (std::size_t i = 0u; i < order.size(); i += 2u) {
            fewer.push_back(boxes[order[i]]); its.push_back(surfaces[order[i]]);
            if (i + 1u == order.size()) break;
            const std::vector<std::uint32_t> &other = surfaces[order[i + 1u]];
            fewer.back() = Together(fewer.back(), boxes[order[i + 1u]]); its.back().insert(its.back().end(), other.begin(), other.end());
        }
        boxes = std::move(fewer); surfaces = std::move(its);
    }
}
// The surfaces of all of them, if the core can touch them: meshes, on blocks that are only turned and shifted. Else none.
inline std::vector<MovedSurface> MovedSurfaces(const void *packed, const Built &built) {
    const auto *base = static_cast<const std::byte *>(packed);
    const auto &h = *static_cast<const HipPackedSceneHeader *>(packed);
    const auto *surfaces = reinterpret_cast<const HipSceneSurface *>(base + h.surfaces.offset);
    const auto *actors = reinterpret_cast<const HipSceneActor *>(base + h.actors.offset);
    const auto *motions = reinterpret_cast<const HipSceneSurfaceMotion *>(base + h.surfaceMotions.offset);
    const auto *movers = reinterpret_cast<const HipSceneMover *>(base + h.movers.offset);
    const auto *links = reinterpret_cast<const GmIso4 *>(base + h.motionLinks.offset);
    const auto turns = [](const GmMat3 &m) {   // (the rows are of length 1 and stand on each other)
        const float *a = &m.basisX.x;
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) { float sum = 0.0f; for (int k = 0; k < 3; ++k) sum += a[3 * r + k] * a[3 * c + k]; if (!(std::fabs(sum - (r == c ? 1.0f : 0.0f)) < 1.0e-4f)) return false; }
        return true;
    };
    std::vector<MovedSurface> all;
    for (std::size_t box = 0u; box < built.moverSurfaces.size(); ++box) for (std::uint32_t surface : built.moverSurfaces[box]) {
        const HipSceneSurface &s = surfaces[surface];
        const HipSceneSurfaceMotion &motion = motions[surface];
        bool turned = turns(movers[motion.mover].blockLocation.rotation);
        for (std::uint32_t link = 0u; link < motion.linkCount; ++link) turned = turned && turns(links[motion.firstLink + link].rotation);
        if (s.type != static_cast<std::uint32_t>(GmSurf::EGmSurfType::Mesh) || !turned) return {};
        const bool trigger = static_cast<std::uint32_t>(actors[s.actorIndex].itemProperties.collisionGroup) == 1u;
        if (s.octreeCellCount != 0u) all.push_back({surface, s.firstOctreeCell, s.octreeCellCount, static_cast<std::uint32_t>(box) | (trigger ? MovedTrigger : 0u)});
    }
    return all;
}
// Where they are in the ticks of a search. (Not for so many places that it would keep the search waiting.)
inline MoverRows RowsOfMovers(const void *packed, const Built &built, std::uint32_t firstMs, std::uint32_t stepMs, std::uint32_t count) {
    MoverRows rows; rows.boxes = built.movers;
    const auto *base = static_cast<const std::byte *>(packed);
    const auto &h = *static_cast<const HipPackedSceneHeader *>(packed);
    if (built.movers.empty() || stepMs == 0u || static_cast<std::size_t>(count) * h.movers.count > 300000u || static_cast<std::size_t>(count) * built.movers.size() > 1000000u) return rows;
    const auto *surfaces = reinterpret_cast<const HipSceneSurface *>(base + h.surfaces.offset);
    const auto *cells = reinterpret_cast<const HipSceneMeshCell *>(base + h.meshCells.offset);
    const auto *motions = reinterpret_cast<const HipSceneSurfaceMotion *>(base + h.surfaceMotions.offset);
    const auto *movers = reinterpret_cast<const HipSceneMover *>(base + h.movers.offset);
    const auto *keys = reinterpret_cast<const tmunlimiter_motion::Key *>(base + h.motionKeys.offset);
    const auto *links = reinterpret_cast<const GmIso4 *>(base + h.motionLinks.offset);
    std::map<std::uint32_t, MoverBox> meshes;   // (in their own space)
    for (const auto &group : built.moverSurfaces) for (std::uint32_t surface : group) {
        const HipSceneSurface &s = surfaces[surface];
        if (meshes.count(s.firstOctreeCell) != 0u) continue;
        MoverBox box{}; bool any = false;
        for (std::uint32_t k = 0u; k < s.octreeCellCount; ++k) if (const auto &cell = cells[s.firstOctreeCell + k]; cell.hasTriangle) {
            const GmVec3 &c = cell.bounds.center, &e = cell.bounds.halfExtents;
            const MoverBox one{{c.x, c.y, c.z}, {e.x, e.y, e.z}, {}};
            box = any ? Together(box, one) : one; any = true;
        }
        if (!any) for (float &half : box.half) half = -1.0e30f;   // (never met)
        meshes.emplace(s.firstOctreeCell, box);
    }
    rows.boxes.reserve((static_cast<std::size_t>(count) + 1u) * built.movers.size());
    std::vector<GmIso4> places(h.movers.count);
    for (std::uint32_t row = 0u; row < count; ++row) {
        for (std::uint32_t m = 0u; m < h.movers.count; ++m) places[m] = TMUnlimiterMovedLocation(tmunlimiter_motion::Keys{keys + movers[m].firstKey, movers[m].keyCount, movers[m].wave}, movers[m].blockLocation, firstMs + row * stepMs);
        for (const auto &group : built.moverSurfaces) {
            MoverBox box{};
            for (std::size_t i = 0u; i < group.size(); ++i) {
                const HipSceneSurfaceMotion &motion = motions[group[i]];
                GmIso4 place = places[motion.mover];
                for (std::uint32_t link = 0u; link < motion.linkCount; ++link) place = tmunlimiter_motion::Compose(links[motion.firstLink + link], place);
                const MoverBox &mesh = meshes.at(surfaces[group[i]].firstOctreeCell);
                const GmVec3 turned = tmunlimiter_motion::Turned(place.rotation, {mesh.center[0], mesh.center[1], mesh.center[2]});
                const float *r = &place.rotation.basisX.x, *t = &place.translation.x, *c = &turned.x;
                MoverBox one{};
                for (int a = 0; a < 3; ++a) {
                    one.center[a] = c[a] + t[a];
                    one.half[a] = std::fabs(r[a]) * mesh.half[0] + std::fabs(r[3 + a]) * mesh.half[1] + std::fabs(r[6 + a]) * mesh.half[2] + 0.05f + 4.0e-6f * (std::fabs(c[a]) + std::fabs(t[a]));
                }
                box = i == 0u ? one : Together(box, one);
            }
            rows.boxes.push_back(box);
        }
    }
    rows.firstMs = firstMs; rows.stepMs = stepMs; rows.count = count;
    return rows;
}
// skewed: whether a surface is turned by what is no rotation, which only the wide core knows what to do with (null: such a scene is refused).
inline Built MakeScene(const void *packed, bool *skewed = nullptr) {
    Built out;
    const auto *base = static_cast<const std::byte *>(packed);
    const auto &h = *static_cast<const HipPackedSceneHeader *>(packed);
    const auto bad = [&](const char *why) { out.good = false; out.why = why; return out; };
    const auto *surfaces = reinterpret_cast<const HipSceneSurface *>(base + h.surfaces.offset);
    const auto *walk = reinterpret_cast<const HipSceneAccelerationCell *>(base + h.accelerationCells.offset);
    const auto *cells = reinterpret_cast<const HipSceneMeshCell *>(base + h.meshCells.offset);
    const auto *leaves = reinterpret_cast<const HipSceneMeshLeaf *>(base + h.meshLeaves.offset);
    const auto *places = reinterpret_cast<const HipSceneSurfacePlace *>(base + h.surfacePlaces.offset);
    const auto *normals = reinterpret_cast<const HipSceneMeshLeafNormal *>(base + h.meshLeafNormals.offset);
    if (h.meshCells.count >= 1u << 27u) return bad("too many triangles");
    if (h.surfaces.count >= NoSurface) return bad("too many surfaces");
    out.order.assign(h.surfaces.count, 0u);
    for (std::uint32_t i = 0u; i < h.surfaces.count; ++i) for (std::uint32_t v : {surfaces[i].firstMaterial, surfaces[i].materialCount, 0u, 0u}) out.ground.push_back(v);
    const auto *motions = reinterpret_cast<const HipSceneSurfaceMotion *>(base + h.surfaceMotions.offset);
    std::map<std::uint32_t, std::uint32_t> roots;
    std::vector<Item> top;
    std::uint64_t order = 0u;
    std::set<std::uint32_t> seen;
    for (std::uint32_t group : {1u, 3u, 4u}) {
        const auto range = h.accelerationGroups[group - 1u];
        if (range.cellCount <= 1u) continue;
        for (std::uint32_t i = 0u; i < range.cellCount; ++i) {
            const auto &cell = walk[range.firstCell + i];
            if (cell.surfaceIndex >= h.surfaces.count) continue;
            const auto &s = surfaces[cell.surfaceIndex];
            if (h.movers.count != 0u && motions[cell.surfaceIndex].mover != HipSceneSurfaceMotion::Still) {
                if (!seen.insert(cell.surfaceIndex).second) return bad("a surface twice");
                out.order[cell.surfaceIndex] = static_cast<std::uint32_t>(++order) - s.firstOctreeCell; order += s.octreeCellCount;   // (nobody asks for it; the others keep their places)
                const GmVec3 &c = cell.bounds.center, &e = cell.bounds.halfExtents;
                out.movers.push_back({{c.x, c.y, c.z}, {e.x, e.y, e.z}, {}});
                out.moverSurfaces.push_back({cell.surfaceIndex});
                continue;
            }
            if (s.type != static_cast<std::uint32_t>(GmSurf::EGmSurfType::Mesh)) return bad("a surface that is no mesh");
            // a place that is no rigid motion?
            const auto &w = places[cell.surfaceIndex].localToWorld.rotation, &m = places[cell.surfaceIndex].worldToLocal.rotation;
            const float *a = &w.basisX.x, *b = &m.basisX.x;
            for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) { float sum = 0; for (int k = 0; k < 3; ++k) sum += b[3 * r + k] * a[3 * k + c]; if (std::fabs(sum - (r == c ? 1.0f : 0.0f)) > 1.9e-6f) { if (skewed == nullptr) return bad("a surface whose place is not rigid"); *skewed = true; } }
            if (!seen.insert(cell.surfaceIndex).second) return bad("a surface twice");
            out.order[cell.surfaceIndex] = static_cast<std::uint32_t>(++order) - s.firstOctreeCell; order += s.octreeCellCount;
            auto found = roots.find(s.firstOctreeCell);
            if (found == roots.end()) {
                std::vector<Item> items;
                const std::vector<std::uint32_t> partner = PairUp(leaves, cells, s.firstOctreeCell, s.octreeCellCount);
                for (std::uint32_t k = 0u; k < s.octreeCellCount; ++k) if (cells[s.firstOctreeCell + k].hasTriangle && partner[k] != Taken) {
                    Item item = Boxed(cells[s.firstOctreeCell + k].bounds, LeafBit | k, NoSurface);
                    if (partner[k] != NoNode) {
                        const Item other = Boxed(cells[partner[k] & NoSurface].bounds, 0u, 0u);
                        for (int a = 0; a < 3; ++a) { item.low[a] = std::min(item.low[a], other.low[a]); item.high[a] = std::max(item.high[a], other.high[a]); }
                    }
                    items.push_back(item);
                }
                const std::size_t from = out.nodes.size();
                found = roots.emplace(s.firstOctreeCell, items.empty() ? NoNode : Build(items, 0u, items.size(), out.nodes)).first;
                // The pieces in the tree's order, four in a node's place.
                const std::size_t to = out.nodes.size();
                std::uint32_t number = static_cast<std::uint32_t>(to) * 4u;
                if (to >= 1u << 28u) return bad("too many triangles");
                for (std::size_t n = from; n < to; ++n) for (int k = 0; k < 8; ++k) {
                    const std::uint32_t child = out.nodes[n].child[k];
                    if (child == NoNode || (child & LeafBit) == 0u) continue;
                    const std::uint32_t own = child & ~LeafBit;
                    const Piece piece = MakePiece(leaves, normals, h.meshLeafNormals.count, s.firstOctreeCell + own, partner[own]);
                    if (number % 4u == 0u) { out.nodes.emplace_back(); std::memset(static_cast<void *>(&out.nodes.back()), 0, sizeof(Node)); }
                    std::memcpy(reinterpret_cast<std::byte *>(&out.nodes.back()) + number % 4u * sizeof(Piece), &piece, sizeof piece);
                    out.nodes[n].child[k] = LeafBit | number++;
                }
            }
            if (found->second != NoNode) top.push_back(Boxed(cell.bounds, found->second, cell.surfaceIndex));
        }
    }
    if (order >= 1u << 27u) return bad("too many triangles");
    for (std::uint32_t i = 0u; i < h.surfaces.count; ++i) out.ground[4u * i + 2u] = out.order[i];
    if (!top.empty()) out.root = Build(top, 0u, top.size(), out.nodes);
    MergeMovers(out.movers, out.moverSurfaces);
    return out;
}
// (the card makes a car, too: one that a script has given another size)
__host__ __device__ inline float MostOf(float a, float b) { return a < b ? b : a; }
__host__ __device__ inline float LeastOf(float a, float b) { return b < a ? b : a; }
__host__ __device__ inline float RootOf(float value) { return sqrtf(value); }
__host__ __device__ inline double RootOf(double value) { return sqrt(value); }
// 'any': not only the Stadium car.
__host__ __device__ inline bool MakeCar(const void *configuration, Car &car, AnyShapes *any = nullptr) {
    const auto &h = *static_cast<const HipPackedStaticConfigurationHeader *>(configuration);
    const auto *shapes = reinterpret_cast<const HipVehicleCollisionShape *>(static_cast<const std::byte *>(configuration) + h.collisionShapes.offset);
    const std::uint32_t count = h.collisionShapes.count;
    if (any == nullptr ? count != 8u : count < 4u || count > 8u) return false;
    if (any != nullptr) memset(static_cast<void *>(any), 0, sizeof *any);
    float reach = 0.0f, flatness = 1.0f;
    for (int a = 0; a < 3; ++a) { car.low[a] = 1e30f; car.high[a] = -1e30f; }
    car.wheelHalf = 0.0f;
    for (int i = 0; i < static_cast<int>(count); ++i) {
        const auto &s = shapes[i]; Shape &o = car.shape[i];
        GmVec3 half = s.localBounds.halfExtents;
        if (!(half.x > 0.01f && half.y > 0.01f && half.z > 0.01f && half.x < 100.0f && half.y < 100.0f && half.z < 100.0f)) return false;   // (the short roots of the exact collision: UnitContact)
        const bool sphere = s.surfaceType == static_cast<std::uint32_t>(GmSurf::EGmSurfType::Sphere);
        if (s.traversalOrder != static_cast<std::uint32_t>(i)) return false;
        if (!sphere && !(half.x > 0.01f && half.y > 0.01f && half.z > 0.01f && half.x < 100.0f && half.y < 100.0f && half.z < 100.0f)) return false;   // (the short roots of the exact collision: UnitContact)
        if (any == nullptr) {
            if (s.surfaceType != static_cast<std::uint32_t>(GmSurf::EGmSurfType::Ellipsoid) || (s.wheelIndex == 0xffffffffu && s.parentShapeIndex != 0xffffffffu)) return false;
        } else {
            if (!sphere && s.surfaceType != static_cast<std::uint32_t>(GmSurf::EGmSurfType::Ellipsoid)) return false;
            if (sphere && (half.x != half.y || half.z != half.y)) return false;
            any->local[i] = s.localPose;
            if (sphere) any->spheres |= 1u << i;
            if (s.wheelIndex == 0xffffffffu) for (std::uint32_t p = s.parentShapeIndex, depth = 0u; p != 0xffffffffu; p = shapes[p].parentShapeIndex) {
                if (p >= count || shapes[p].wheelIndex != 0xffffffffu || ++depth > 4u) return false;
                any->parents[i] = any->parents[i] << 8u | (p + 1u);
            }
        }
        const GmVec3 exact = half;
        if (sphere && half.y > 1.0f) half = {half.x * half.y, half.y * half.y, half.z * half.y};   // (so far away the exact collision still takes the end of an edge, EmitEndpointB)
        if (s.wheelIndex != 0xffffffffu && s.wheelIndex >= 4u) return false;
        if (s.localBounds.center.x != 0.0f || s.localBounds.center.y != 0.0f || s.localBounds.center.z != 0.0f) return false;
        const GmIso4 pose = s.wheelIndex == 0xffffffffu ? s.bodyPose : h.wheels.wheels[s.wheelIndex].restSurfacePose;
        const float *r = &pose.rotation.basisX.x, *t = &pose.translation.x, *e = &half.x;
        reach = MostOf(reach, RootOf(half.x * half.x + half.y * half.y + half.z * half.z));
        const float least = LeastOf(half.x, LeastOf(half.y, half.z));
        flatness = MostOf(flatness, half.x * half.y * half.z / (least * least * least));
        o.perLeast = 0.0f; o.wheel = s.wheelIndex == 0xffffffffu ? 4u : s.wheelIndex;
        for (int a = 0; a < 9; ++a) o.axis[a] = r[a];
        for (int a = 0; a < 3; ++a) {
            o.center[a] = t[a]; o.perRadius[a] = 1.0f / e[a]; o.radius[a] = (&exact.x)[a]; o.perLeast = MostOf(o.perLeast, o.perRadius[a]);
            float x = r[a] * e[0], y = r[3 + a] * e[1], z = r[6 + a] * e[2];
            o.half[a] = RootOf(x * x + y * y + z * z) * 1.0001f + 0.0005f;
            if (o.wheel == 4u || a != 1) { car.low[a] = LeastOf(car.low[a], t[a] - o.half[a]); car.high[a] = MostOf(car.high[a], t[a] + o.half[a]); }
            else car.wheelHalf = MostOf(car.wheelHalf, o.half[a]);
            o.low[a] = t[a] - o.half[a]; o.high[a] = t[a] + o.half[a];
        }
        for (int k = 0; k < 6; ++k) o.support[k] = 0.0f;
        for (int k = 0; k < 3; ++k) {
            const float *x = r + 3 * k, m = e[k] * e[k] * 1.0002f;
            o.support[0] += m * x[0] * x[0]; o.support[1] += m * x[1] * x[1]; o.support[2] += m * x[2] * x[2];
            o.support[3] += 2.0f * m * x[0] * x[1]; o.support[4] += 2.0f * m * x[1] * x[2]; o.support[5] += 2.0f * m * x[2] * x[0];
        }
        o.material = s.wheelIndex != 0xffffffffu && h.tuning.contactResponse.singleMaterial < EPlugSurfaceMaterialId_Count ? static_cast<std::uint32_t>(h.tuning.contactResponse.singleMaterial) : s.surfaceMaterial;
    }
    for (std::uint32_t i = count; i < 8u; ++i) {   // (a shape that nothing ever comes near)
        Shape &o = car.shape[i];
        memset(static_cast<void *>(&o), 0, sizeof o);
        o.center[1] = 1.0e5f; o.axis[0] = o.axis[4] = o.axis[8] = 1.0f; o.wheel = 4u; o.perLeast = 1.0f;
        for (int a = 0; a < 3; ++a) { o.perRadius[a] = 1.0f; o.radius[a] = 1.0e-3f; }
    }
    std::uint32_t others = 4u, wheels = 0u;
    for (std::uint32_t i = 0u; i < 8u; ++i) {
        const Shape &s = car.shape[i];
        const std::uint32_t at = s.wheel < 4u ? s.wheel : others++;
        if (at >= 8u) return false;
        if (s.wheel < 4u) wheels |= 1u << s.wheel;
        car.hot.x[at] = s.center[0]; car.hot.y[at] = s.center[1]; car.hot.z[at] = s.center[2]; car.hot.shape[at] = i;
        // The sum over the axes of (axis . p / radius)^2 as the square of (x * 0, y * 1 + z * 2, z * 3): x is alone in it, as is tested below.
        double xx = 0.0, yy = 0.0, zz = 0.0, yz = 0.0;
        for (int k = 0; k < 3; ++k) { const double x = double(s.axis[3 * k]) * s.perRadius[k], y = double(s.axis[3 * k + 1]) * s.perRadius[k], z = double(s.axis[3 * k + 2]) * s.perRadius[k]; xx += x * x; yy += y * y; zz += z * z; yz += y * z; }
        const float *m = s.axis;
        const double hand = m[0] * (double(m[4]) * m[8] - double(m[5]) * m[7]) - m[1] * (double(m[3]) * m[8] - double(m[5]) * m[6]) + m[2] * (double(m[3]) * m[7] - double(m[4]) * m[6]);
        float (&unit)[4] = car.hot.unit[at];
        unit[0] = static_cast<float>(hand < 0.0 ? -RootOf(xx) : RootOf(xx)); unit[1] = static_cast<float>(RootOf(yy)); unit[2] = static_cast<float>(yz / RootOf(yy)); unit[3] = static_cast<float>(RootOf(zz - yz * yz / yy));
        car.hot.least[at] = s.perLeast;
    }
    if (wheels != 15u || others != 8u) return false;
    // The sieve asks the four wheels as one ellipsoid with its axis across the car, and the others as turned about that axis alone.
    Hot &hot = car.hot;
    float across = 0.0f, around = 0.0f, low[3][8], high[3][8], sides[2][3][2], heights[2] = {1e30f, -1e30f}, tall = 0.0f;
    for (auto &side : sides) for (auto &axis : side) { axis[0] = 1e30f; axis[1] = -1e30f; }
    for (int i = 0; i < 8; ++i) {
        const float *s = car.shape[hot.shape[i]].support;
        if (s[3] != 0.0f || s[5] != 0.0f || (i < 4 && s[4] != 0.0f)) return false;
        if (i < 4) { across = MostOf(across, s[0]); around = MostOf(around, MostOf(s[1], s[2])); }
        else for (int k = 0; k < 4; ++k) hot.support[i - 4][k] = s[k < 3 ? k : 4];
    }
    hot.wheel[0] = across; hot.wheel[1] = around;
    for (int i = 0; i < 8; ++i) {
        for (int k = 0; k < 4; ++k) hot.sieve[i][k] = i >= 4 ? hot.support[i - 4][k] : k == 0 ? across : k == 3 ? 0.0f : around;
        const float *r = car.shape[hot.shape[i]].radius; hot.widest[i] = MostOf(r[0], MostOf(r[1], r[2])) * 1.0001f;
    }
    for (int i = 0; i < 8; ++i) for (int a = 0; a < 3; ++a) {
        const float half = RootOf(i < 4 ? (a == 0 ? across : around) : hot.support[i - 4][a]) * 1.0002f + 0.002f, center = a == 0 ? hot.x[i] : a == 1 ? hot.y[i] : hot.z[i];
        low[a][i] = center - half; high[a][i] = center + half;
        if (a == 1 && i < 4) { tall = half; heights[0] = LeastOf(heights[0], center - 0.3f); heights[1] = MostOf(heights[1], center + 0.15f); }
        else if (hot.shape[i] < count) for (int k = 0; k < 2; ++k) { const float at = k == 0 ? high[a][i] : low[a][i]; sides[k][a][0] = LeastOf(sides[k][a][0], at); sides[k][a][1] = MostOf(sides[k][a][1], at); }
    }
    const auto counts = [](float (&to)[4], const float (&up)[2], const float (&down)[2], float half) {   // (a little more than the sides, so that the last level is one that has all behind it)
        const float a = 0.98f / (up[1] - up[0] + 0.01f), b = 0.98f / (down[1] - down[0] + 0.01f);
        to[0] = a; to[1] = 0.01f - (up[0] + half) * a; to[2] = -b; to[3] = 0.99f + (down[0] - half) * b;
    };
    counts(hot.levels[0], sides[0][0], sides[1][0], 0.0f); counts(hot.levels[1], sides[0][2], sides[1][2], 0.0f); counts(hot.levels[2], sides[0][1], sides[1][1], 0.0f); counts(hot.levels[3], heights, heights, tall);
    hot.begin = 0.01f - heights[0] * hot.levels[3][0];
    memset(hot.boxes, 0, sizeof hot.boxes); memset(hot.tall, 0, sizeof hot.tall);
    for (int i = 0; i < 8; ++i) {
        const auto put = [&](std::uint32_t &word, std::uint32_t level) { word |= (level | 0x80u) << (8 * (i & 3)); };
        for (int k = 0; k < 2; ++k) { const float (&n)[4] = hot.levels[k]; const int a = 2 * k; put(hot.boxes[4 * k + i / 4], LevelOf(high[a][i], n[0], n[1])); put(hot.boxes[4 * k + 2 + i / 4], LevelOf(low[a][i], n[2], n[3])); }
        if (i >= 4) { const float (&n)[4] = hot.levels[2]; put(hot.tall[0], LevelOf(high[1][i], n[0], n[1])); put(hot.tall[1], LevelOf(low[1][i], n[2], n[3])); }
    }
#if defined(NEAR_PRINT) && !defined(__HIP_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    for (int i = 0; i < 8; ++i) std::fprintf(stderr, "shape %d x %.3f %.3f y %.3f %.3f z %.3f %.3f\n", i, low[0][i], high[0][i], low[1][i], high[1][i], low[2][i], high[2][i]);
#endif
    car.reach = reach * 1.0001f; car.flatness = flatness * 1.0001f;
    car.plain = 0u;
    for (std::uint32_t i = 0u; i < 8u; ++i) {
        const std::uint32_t s = car.hot.shape[i];
        Shape &o = car.shape[s];
        const float (&a)[9] = o.axis;
        const bool pitched = a[0] == 1.0f && a[1] == 0.0f && a[2] == 0.0f && a[3] == 0.0f && a[6] == 0.0f && (o.wheel >= 4u || (a[4] == 1.0f && a[5] == 0.0f && a[7] == 0.0f && a[8] == 1.0f));
        const bool nose = a[0] == 0.0f && a[1] == 0.0f && a[2] == 1.0f && a[4] == 0.0f && a[5] == 0.0f && a[6] == 0.0f && a[3] != 0.0f && a[7] != 0.0f && o.wheel >= 4u;
        o.rows[0] = nose ? a[3] : a[4]; o.rows[1] = a[5]; o.rows[2] = a[7]; o.rows[3] = a[8]; o.nose = nose ? 1u : 0u;
        if (s < count && (pitched || nose) && (any == nullptr || ((any->spheres >> s & 1u) == 0u && any->parents[s] == 0u))) car.plain |= 1u << i;
    }
    if (any != nullptr) for (std::uint32_t i = 0u; i < 8u; ++i) car.plain |= (any->spheres >> car.hot.shape[i] & 1u) << (8u + i);   // (and which of Hot's are spheres, for the map table)
    return true;
}
// For the map table, where a car has less than eight shapes: those that are not there lie where another one is, and reach nowhere (a root of less than nothing: near_table.cuh's boxes leave out what is no number, its planes find it on no side).
inline bool ShapeThere(const Car &car, std::uint32_t hot) { return car.hot.y[hot] < 9.0e4f; }
inline void TableCar(Car &car) {
    std::uint32_t there = 4u;
    while (there < 8u && !ShapeThere(car, there)) ++there;
    if (there == 8u) return;
    for (std::uint32_t i = 4u; i < 8u; ++i) if (!ShapeThere(car, i)) {
        car.hot.x[i] = car.hot.x[there]; car.hot.y[i] = car.hot.y[there]; car.hot.z[i] = car.hot.z[there];
        for (int k = 0; k < 3; ++k) car.hot.support[i - 4u][k] = -1.0f;
        car.hot.support[i - 4u][3] = 0.0f;
    }
}
}  // namespace nearlist
