// Generated from src/simulation/backends/cuda/core/map_fill.h by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// Filling the map table (map_table.h) on the card: what a block's cells hold is worked out in floats relative to the block, the same on the host (tests) and on the card.
// The host makes the pieces once and names, for every block that is asked for, the pieces that can reach it; the card tests the cells.
#pragma once
#include <algorithm>
#include "simulation/backends/hip/generated/core/map_table.h"
#if !defined(__HIPCC__) && !defined(__HIPCC__) && !defined(__host__)
#define __host__
#define __device__
#endif
namespace nearlist {
constexpr std::uint32_t MostCandidates = 65536u;  // pieces that reach a block; one with more goes by the lists everywhere
constexpr std::uint32_t FewCandidates = 1024u;    // one with more is a crowded block: MapFillPlan::Crowd
constexpr std::uint32_t MostOfCell = 4096u;       // and for a coarse cell of such a block, of those that a wheel in it may reach
constexpr std::uint32_t CoarseCells = BodyCells, FinePerCoarse = WheelCells / BodyCells;
// A crowded block's cells with so many names or more go by how near their middle is to the nearest of those pieces, in parts of a wheel's reach. A wheel stands about 0.9 of it above its ground:
// farther off than Aloft a cell is split. Most of such cells lie nearer, in the ground or a little above it, and no wheel's middle comes there: their lists would be nine tenths of all names. Nearer than Sunk
// they have none (TooMany: a car that is there all the same asks the map's other lists).
constexpr std::uint32_t SplitLeast = 13u;
constexpr float Aloft = 0.5f, Sunk = 0.23f;
constexpr std::uint32_t EightWords = 24u;         // of an eight as the host sends it: its names, its boxes
struct alignas(16) FillPiece {
    float corner[2][3][3];   // of its triangles, as far out as the exact test may see them (TableMaker::Placed::reached), from the anchor block's corner
    std::int32_t anchor[3];  // in blocks, from the table's origin
    float normal[3], offset, room[2], box[2], extent;   // (offset: of the plane, from the anchor block's corner; room, box: for a wheel and for the body)
    std::uint32_t kind;      // 1: two triangles, 2: its plane is known
    std::uint32_t unused;
};
static_assert(sizeof(FillPiece) == 128u);
struct FillWanted { std::uint32_t at, first, count, number; };   // a block: its place in the index, its candidates (of a crowded one, what Crowd says), its number among the blocks (one that no piece reaches is EmptyBlock)
constexpr std::uint32_t EmptyBlock = 2u, RimBlock = 3u, FirstBlock = 4u;   // (0, 1 and the rim, of whose places none is ever made: every cell says TooMany)
struct FillReach { float wheel, body, aside, slack; };   // (aside: TableMaker::NearTo)

struct FillVec { float x, y, z; };
__host__ __device__ inline FillVec operator-(const FillVec &a, const FillVec &b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__host__ __device__ inline FillVec operator+(const FillVec &a, const FillVec &b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__host__ __device__ inline FillVec operator*(const FillVec &a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__host__ __device__ inline float FillDot(const FillVec &a, const FillVec &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ inline float FillLeast(float a, float b) { return a < b ? a : b; }
__host__ __device__ inline float FillMost(float a, float b) { return a > b ? a : b; }
__host__ __device__ inline float FillClamp(float v, float l, float h) { return v < l ? l : v > h ? h : v; }
__host__ __device__ inline float FillSize(float v) { return v < 0.0f ? -v : v; }

// A piece as a block sees it. pad: more than all rounding of what follows (24 bits, some ten operations on numbers up to 'extent').
struct FillLocal { FillVec corner[2][3], normal; float offset, room[2], box[2], pad; std::uint32_t kind; };
__host__ __device__ inline FillLocal FillLocalOf(const FillPiece &p, const std::int32_t (&block)[3]) {
    FillLocal l;
    const FillVec by = {static_cast<float>(p.anchor[0] - block[0]) * BlockSize, static_cast<float>(p.anchor[1] - block[1]) * BlockSize, static_cast<float>(p.anchor[2] - block[2]) * BlockSize};
    for (int half = 0; half < 2; ++half) for (int i = 0; i < 3; ++i) l.corner[half][i] = FillVec{p.corner[half][i][0], p.corner[half][i][1], p.corner[half][i][2]} + by;
    l.normal = {p.normal[0], p.normal[1], p.normal[2]}; l.offset = p.offset + FillDot(l.normal, by); l.kind = p.kind; for (int k = 0; k < 2; ++k) { l.room[k] = p.room[k]; l.box[k] = p.box[k]; }
    l.pad = 3.0e-6f * (p.extent + FillSize(by.x) + FillSize(by.y) + FillSize(by.z) + 16.0f);
    return l;
}
__host__ __device__ inline FillVec FillClosest(const FillVec &p, const FillVec &a, const FillVec &b, const FillVec &c) {
    const FillVec ab = b - a, ac = c - a, ap = p - a; const float d1 = FillDot(ab, ap), d2 = FillDot(ac, ap); if (d1 <= 0.0f && d2 <= 0.0f) return a;
    const FillVec bp = p - b; const float d3 = FillDot(ab, bp), d4 = FillDot(ac, bp); if (d3 >= 0.0f && d4 <= d3) return b;
    const float vc = d1 * d4 - d3 * d2; if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return d1 - d3 > 0.0f ? a + ab * (d1 / (d1 - d3)) : a;
    const FillVec cp = p - c; const float d5 = FillDot(ab, cp), d6 = FillDot(ac, cp); if (d6 >= 0.0f && d5 <= d6) return c;
    const float vb = d5 * d2 - d1 * d6; if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return d2 - d6 > 0.0f ? a + ac * (d2 / (d2 - d6)) : a;
    const float va = d3 * d6 - d5 * d4; if (va <= 0.0f && d4 - d3 >= 0.0f && d5 - d6 >= 0.0f) return (d4 - d3) + (d5 - d6) > 0.0f ? b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))) : b;
    const float n = va + vb + vc; return n != 0.0f ? a + (ab * (vb / n) + ac * (vc / n)) : a;
}
// Whether a triangle is farther from a box than 'reach' for certain. The point next to the box is only a guess at the plane between them: the plane itself is looked at.
__host__ __device__ inline bool FillApart(const FillVec &a, const FillVec &b, const FillVec &c, const FillVec &low, const FillVec &high, float reach) {
    const float gx = FillMost(0.0f, FillMost(FillLeast(a.x, FillLeast(b.x, c.x)) - high.x, low.x - FillMost(a.x, FillMost(b.x, c.x)))), gy = FillMost(0.0f, FillMost(FillLeast(a.y, FillLeast(b.y, c.y)) - high.y, low.y - FillMost(a.y, FillMost(b.y, c.y)))),
                gz = FillMost(0.0f, FillMost(FillLeast(a.z, FillLeast(b.z, c.z)) - high.z, low.z - FillMost(a.z, FillMost(b.z, c.z))));
    if ((gx * gx + gy * gy + gz * gz) * 0.999999f > reach * reach) return true;
    FillVec p = (low + high) * 0.5f;
    for (int turn = 0; turn < 12; ++turn) {
        const FillVec q = FillClosest(p, a, b, c), at = {FillClamp(q.x, low.x, high.x), FillClamp(q.y, low.y, high.y), FillClamp(q.z, low.z, high.z)}, d = q - at;
        const float far2 = FillDot(d, d);
        if (!(far2 > reach * reach)) return false;
        const FillVec u = d * (0.999999f / sqrtf(far2));   // (not longer than 1)
        const float box = FillMost(u.x * low.x, u.x * high.x) + FillMost(u.y * low.y, u.y * high.y) + FillMost(u.z * low.z, u.z * high.z), least = FillLeast(FillDot(u, a), FillLeast(FillDot(u, b), FillDot(u, c)));
        if (least - box > reach) return true;
        p = at;
    }
    return false;
}
// Whether the half of a piece belongs into the list of a cell (its box: low, high, grown by the slack already).
__host__ __device__ inline bool FillNear(const FillLocal &t, int half, const FillVec &low, const FillVec &high, float reach, float aside, int body) {
    if ((t.kind & 2u) != 0u) {
        const FillVec m = (low + high) * 0.5f, e = high - m; const float d = FillDot(t.normal, m) - t.offset, ext = FillSize(t.normal.x) * e.x + FillSize(t.normal.y) * e.y + FillSize(t.normal.z) * e.z, room = t.room[body] + t.pad;
        if (d + ext < -aside - room || d - ext > reach + room) return false;
    }
    return !FillApart(t.corner[half][0], t.corner[half][1], t.corner[half][2], low, high, reach + t.box[body] + t.pad);
}
__host__ __device__ inline void FillCell(std::uint32_t x, std::uint32_t y, std::uint32_t z, float size, float slack, FillVec &low, FillVec &high) {
    const FillVec at = {static_cast<float>(x) * size, static_cast<float>(y) * size, static_cast<float>(z) * size};
    low = at - FillVec{slack, slack, slack}; high = at + FillVec{size + slack, size + slack, size + slack};
}
__host__ __device__ inline void FillCoarse(std::uint32_t c, float slack, FillVec &low, FillVec &high) { constexpr std::uint32_t m = (1u << BodyBits) - 1u; FillCell(c & m, c >> BodyBits & m, c >> 2u * BodyBits, BlockSize / (m + 1u), slack, low, high); }
struct FillPlace { std::uint32_t x, y, z; };
__host__ __device__ inline FillPlace FillPlaceOf(std::uint32_t c) {   // (CellOf the other way)
    constexpr std::uint32_t m = (1u << (WheelBits - 2u)) - 1u;
    return {(c & 3u) | (c >> 5u & m) << 2u, (c >> 4u & 1u) | c >> (2u * WheelBits + 1u) << 1u, (c >> 2u & 3u) | (c >> (WheelBits + 3u) & m) << 2u};
}
__host__ __device__ inline void FillFine(std::uint32_t c, float slack, FillVec &low, FillVec &high) { constexpr std::uint32_t m = (1u << WheelBits) - 1u; const FillPlace at = FillPlaceOf(c); FillCell(at.x, at.y, at.z, BlockSize / (m + 1u), slack, low, high); }
__host__ __device__ inline std::uint32_t FillCoarseOf(std::uint32_t c) {   // the coarse cell of a fine one
    constexpr std::uint32_t s = WheelBits - BodyBits;
    const FillPlace at = FillPlaceOf(c);
    return at.x >> s | at.y >> s << BodyBits | at.z >> s << 2u * BodyBits;
}
// How far a piece reaches along n, with all that anything of it can be touched from.
__host__ __device__ inline float FillTop(const FillLocal &t, const FillVec &n, float slack) {
    float most = FillMost(FillDot(n, t.corner[0][0]), FillMost(FillDot(n, t.corner[0][1]), FillDot(n, t.corner[0][2])));
    if ((t.kind & 1u) != 0u) most = FillMost(most, FillMost(FillDot(n, t.corner[1][0]), FillMost(FillDot(n, t.corner[1][1]), FillDot(n, t.corner[1][2]))));
    return most + (t.box[1] + t.pad + slack);
}
// What the look-up's comparison of the body with such a plane is off by (near.cuh, LookUp), u = 2^-24, M the greatest coordinate of the map: n . t, three products and two sums, 3 u |n| |t|; less the offset, which was rounded once, and once more by the subtraction, 2 u (|n . t| + ..);
// |t| <= 1.74 M: together less than 9 u M (TableMaker::added). In the car's space: n in its axes, 3 u each, times places up to 3 m, below 2e-6 m; the root is not taken: beyond^2 against n . support n, 8 u of 4 m^2, which is less than 1e-6 m of a reach of 0.1 m and more. How far a piece can be touched
// from is in FillTop already. So BodyRoom, 2 cm, is enough as long as 9 u M is less than half of it: M up to 18 km (MapFillPlan::Prepare asks). floor_check tries it: with no room at all it loses nothing, with 5 mm less than none a thousand touches.
struct FillFloor { FillVec normal[2]; float offset[2]; };   // (offsets from the block's corner)
// 1: behind the first plane, 2: behind the second one, 3: behind both. The four parts of a body's list are in the order 1, 0, 2, 3 (near_scene.h, BodyCell).
__host__ __device__ inline std::uint32_t FillBehind(const FillLocal &t, const FillFloor &f, float slack) { return (FillTop(t, f.normal[0], slack) <= f.offset[0] ? 1u : 0u) | (FillTop(t, f.normal[1], slack) <= f.offset[1] ? 2u : 0u); }
__host__ __device__ inline std::uint32_t FillPart(std::uint32_t behind) { return behind == 1u ? 0u : behind == 0u ? 1u : behind; }
// A piece's box as PieceBox has it, in steps from the block's corner less BoxAside.
__host__ __device__ inline PieceBox BoxOf(const FillLocal &p, float slack) {
    FillVec low = p.corner[0][0], high = low;
    for (std::uint32_t half = 0u; half < 1u + (p.kind & 1u); ++half) for (std::uint32_t i = 0u; i < 3u; ++i) { const FillVec &c = p.corner[half][i]; low = {FillLeast(low.x, c.x), FillLeast(low.y, c.y), FillLeast(low.z, c.z)}; high = {FillMost(high.x, c.x), FillMost(high.y, c.y), FillMost(high.z, c.z)}; }
    const float room = p.box[1] + p.pad + slack, from = static_cast<float>(BoxAside), steps = static_cast<float>(StepsAMeter);
    const auto down = [&](float v) { return static_cast<std::uint32_t>(FillClamp(floorf((v - room + from) * steps) - 1.0f, 0.0f, 511.0f)); };
    const auto up = [&](float v) { return static_cast<std::uint32_t>(FillClamp(ceilf((v + room + from) * steps) + 1.0f, 0.0f, 511.0f)); };
    return {down(low.x) | down(low.y) << 10u | down(low.z) << 20u, up(high.x) | up(high.y) << 10u | up(high.z) << 20u | BoxHigh};
}
// How much of a cell is so far before a plane that a car's middle can be there (TableMaker::FloorLeast): 0 to 1.
__host__ __device__ inline float FillPortion(const FillVec &normal, float offset, const FillVec &middle, const FillVec &half) {
    const float wide = FillSize(normal.x) * half.x + FillSize(normal.y) * half.y + FillSize(normal.z) * half.z;
    return FillClamp((FillDot(normal, middle) + wide - offset - static_cast<float>(TableMaker::FloorLeast)) / (2.0f * wide), 0.0f, 1.0f);
}
// (the tests' way, on the host; the card chooses among a few planes of the block, FillNames. Which planes are chosen changes no result.) The planes of a cell of the body's, as TableMaker::Floors chooses them, of fewer. each(f): f(piece) for all of its list; low, high: the cell.
constexpr std::uint32_t FillTries = 24u;
template <class Each> __host__ __device__ inline FillFloor FillFloors(const Each &each, const FillVec &low, const FillVec &high, float slack) {
    const FillVec middle = (low + high) * 0.5f, half = high - middle; FillVec tried[FillTries]; FillFloor floor;
    for (int k = 0; k < 2; ++k) {
        FillVec best = {0.0f, 0.0f, 0.0f}; float at = -1.0f, most = 0.0f; std::uint32_t tries = 0u;   // (nothing is behind a plane without a normal and below 0)
        each([&](const FillLocal &c) {
            if ((c.kind & 2u) == 0u || c.box[1] > 0.1f || tries == FillTries) return;
            const float wide = FillSize(c.normal.x) * half.x + FillSize(c.normal.y) * half.y + FillSize(c.normal.z) * half.z, before = FillDot(c.normal, middle) + wide - c.offset - static_cast<float>(TableMaker::FloorLeast);
            if (before <= 0.0f) return;
            std::uint32_t again = 0u; for (std::uint32_t i = 0u; i < tries; ++i) again += FillDot(tried[i], c.normal) > 0.99999f ? 1u : 0u;
            if (again > 1u) return;
            tried[tries++] = c.normal;
            const float limit = c.offset + static_cast<float>(TableMaker::FloorSlack); float n = 0.0f, far = -1.0e30f;
            each([&](const FillLocal &t) { const float h = FillTop(t, c.normal, slack); if (h <= limit) { n += k == 1 && FillTop(t, floor.normal[0], slack) <= floor.offset[0] ? 0.3f : 1.0f; far = FillMost(far, h); } });
            if (n == 0.0f) return;
            const float worth = n * FillLeast(1.0f, (FillDot(c.normal, middle) + wide - far - static_cast<float>(TableMaker::FloorLeast)) / (2.0f * wide));
            if (worth > most) { most = worth; best = c.normal; at = far; }
        });
        floor.normal[k] = best; floor.offset[k] = at;
    }
    return floor;
}
// A list's name while equal ones are looked for: 128 bits; the first half finds its place, the second one is compared.
struct FillKey {
    std::uint64_t a = 0x9e3779b97f4a7c15ull, b = 0xc2b2ae3d27d4eb4full;
    __host__ __device__ void Add(std::uint32_t e) {
        a = (a ^ e) * 0xff51afd7ed558ccdull; a ^= a >> 32u; b = (b + e + 1u) * 0xd6e8feb86659fd93ull; b ^= b >> 29u;
    }
};

// What there is of a map, to choose from it the part that its table is for: the boxes of all surfaces and of all triangles, in the world.
struct MapAround {
    struct Box { float low[3], high[3]; };
    std::vector<Box> surfaces, triangles;
    MapAround(const void *packed, const Built &near) {
        if (!near.good || near.root == NoNode) return;
        const auto &h = *static_cast<const HipPackedSceneHeader *>(packed); const auto *places = reinterpret_cast<const HipSceneSurfacePlace *>(static_cast<const char *>(packed) + h.surfacePlaces.offset);
        const auto *all = reinterpret_cast<const Piece *>(near.nodes.data());
        std::vector<std::pair<std::uint32_t, std::uint32_t>> todo{{near.root, NoSurface}};
        while (!todo.empty()) {
            const auto [at, of] = todo.back(); todo.pop_back(); const Node &node = near.nodes[at];
            for (int k = 0; k < 8; ++k) {
                const std::uint32_t child = node.child[k]; if (child == NoNode) continue;
                const std::uint32_t surface = of == NoSurface ? node.surface[k] : of;
                if (of == NoSurface && surface != NoSurface) surfaces.push_back({{node.lowX[k], node.lowY[k], node.lowZ[k]}, {node.highX[k], node.highY[k], node.highZ[k]}});
                if ((child & LeafBit) == 0u) { todo.push_back({child, surface}); continue; }
                const Piece &p = all[child & ~LeafBit]; const GmIso4 &w = places[surface].localToWorld; const auto &r = w.rotation; Box b{{1.0e30f, 1.0e30f, 1.0e30f}, {-1.0e30f, -1.0e30f, -1.0e30f}};
                for (const GmVec3 &v : p.corners) { const float c[3] = {r.basisX.x * v.x + r.basisY.x * v.y + r.basisZ.x * v.z + w.translation.x, r.basisX.y * v.x + r.basisY.y * v.y + r.basisZ.y * v.z + w.translation.y, r.basisX.z * v.x + r.basisY.z * v.y + r.basisZ.z * v.z + w.translation.z}; for (int a = 0; a < 3; ++a) { b.low[a] = std::min(b.low[a], c[a]); b.high[a] = std::max(b.high[a], c[a]); } }
                triangles.push_back(b);
            }
        }
    }
    static bool Wide(const Box &b) { double d = 0.0; for (int a = 0; a < 3; ++a) d += (double(b.high[a]) - b.low[a]) * (double(b.high[a]) - b.low[a]); return !(d < 400.0 * 400.0); }   // (as TableMaker::Prepare)
    // The part 'aside' round the path (or all there is, if that is less), in whole blocks: the path with 24 m round it, and round the outermost triangles enough that nothing reaches the rim (TableMaker::Aside and a block). How many triangles are in it.
    std::size_t Region(const std::vector<GmVec3> &path, double aside, double (&region)[6]) const {
        double from[6] = {1.0e30, 1.0e30, 1.0e30, -1.0e30, -1.0e30, -1.0e30}, map[6] = {1.0e30, 1.0e30, 1.0e30, -1.0e30, -1.0e30, -1.0e30};
        for (const GmVec3 &at : path) for (int a = 0; a < 3; ++a) { const double v = a == 0 ? at.x : a == 1 ? at.y : at.z; from[a] = std::min(from[a], v); from[3 + a] = std::max(from[3 + a], v); }
        for (const Box &b : triangles) if (!Wide(b)) for (int a = 0; a < 3; ++a) { map[a] = std::min(map[a], double(b.low[a])); map[3 + a] = std::max(map[3 + a], double(b.high[a])); }
        for (int a = 0; a < 3; ++a) {
            const double low = std::min(from[a] - 24.0, std::max(from[a] - aside, map[a] - TableMaker::Aside - 2.0 * BlockSize)), high = std::max(from[3 + a] + 24.0, std::min(from[3 + a] + aside, map[3 + a] + TableMaker::Aside + 2.0 * BlockSize));
            region[a] = std::floor(low / BlockSize) * BlockSize; region[3 + a] = std::ceil(high / BlockSize) * BlockSize;
        }
        std::size_t count = 0u; for (const Box &b : triangles) { bool out = false; for (int a = 0; a < 3; ++a) out = out || b.low[a] > region[3 + a] + TableMaker::Aside || b.high[a] < region[a] - TableMaker::Aside; count += out ? 0u : 1u; }
        return count;
    }
};

// How much of a run goes over crowded ground: where more than so many triangles have a box that comes within 'round' metres of the car's place. (A few ms: no more than 4,096 places go down the trees, and no farther than that many.)
inline double CrowdedShare(const void *packed, const Built &near, const std::vector<GmVec3> &path, std::uint32_t many, float round) {
    if (!near.good || near.root == NoNode || path.empty()) return 0.0;
    const auto &h = *static_cast<const HipPackedSceneHeader *>(packed); const auto *places = reinterpret_cast<const HipSceneSurfacePlace *>(static_cast<const char *>(packed) + h.surfacePlaces.offset);
    struct There { std::uint32_t node; bool world; GmVec3 at; };   // (under a surface: in its own axes)
    const std::size_t step = (path.size() - 1u) / 4096u + 1u; std::size_t crowded = 0u, seen = 0u; std::vector<There> todo;
    for (std::size_t p = 0u; p < path.size(); p += step, ++seen) {
        std::uint32_t count = 0u; todo.assign(1u, There{near.root, true, path[p]});
        while (!todo.empty() && count <= many) {
            const There its = todo.back(); todo.pop_back(); const Node &node = near.nodes[its.node]; const GmVec3 &at = its.at;
            for (int k = 0; k < 8; ++k) {
                const std::uint32_t child = node.child[k];
                if (child == NoNode || node.lowX[k] > at.x + round || node.highX[k] < at.x - round || node.lowY[k] > at.y + round || node.highY[k] < at.y - round || node.lowZ[k] > at.z + round || node.highZ[k] < at.z - round) continue;
                if ((child & LeafBit) != 0u) { ++count; continue; }
                There next{child, its.world, at};
                if (its.world && node.surface[k] != NoSurface) {
                    const GmIso4 &w = places[node.surface[k]].localToWorld; const auto &r = w.rotation; const GmVec3 d = {at.x - w.translation.x, at.y - w.translation.y, at.z - w.translation.z};
                    next.world = false; next.at = {r.basisX.x * d.x + r.basisX.y * d.y + r.basisX.z * d.z, r.basisY.x * d.x + r.basisY.y * d.y + r.basisY.z * d.z, r.basisZ.x * d.x + r.basisZ.y * d.y + r.basisZ.z * d.z};
                }
                todo.push_back(next);
            }
        }
        crowded += count > many ? 1u : 0u;
    }
    return static_cast<double>(crowded) / static_cast<double>(seen);
}

// The host's part: the pieces round the run, and which of them reach a block.
struct MapFillPlan {
    TableMaker maker;   // (its pieces, index and reaches; its own cells stay empty)
    std::vector<FillPiece> pieces; std::vector<Named> names; std::vector<MapFace> faces; std::vector<FlatPiece> flat;
    FillReach reach{};
    std::uint32_t bins[3]{}; std::vector<std::uint32_t> binFirst, binned, large;
    static constexpr std::uint32_t Bin = 4u;   // blocks
    std::vector<float> lows, highs;   // of the pieces, grown, in blocks from the origin
    std::vector<float> leasts, mosts;   // the same, but no farther from a triangle's own box than a shape can touch it from (TableMaker::BoxReach): which blocks a piece is for
    bool good = false;
    // region: TableMaker::Prepare.
    void Prepare(const void *packed, const Built &near, const Car &car, const double *region) {
        maker.Prepare(packed, near, car, region);
        if (!maker.good || maker.added > 0.5 * BodyRoom || maker.pieces.size() >= std::size_t{1} << 24u) return;   // (a cell of one piece holds its number in 24 bits)
        MapTable &t = maker.table;
        reach = {float(maker.wheelReach) * 1.0000002f, float(maker.bodyAll) * 1.0000002f, float(maker.bodyAside) * 1.0000002f, float(maker.slack) + 1.0e-6f};
        for (int a = 0; a < 3; ++a) bins[a] = (t.size[a] + Bin - 1u) / Bin;
        std::vector<TableMaker::Placed> kept; kept.reserve(maker.pieces.size()); pieces.reserve(maker.pieces.size()); lows.reserve(3u * maker.pieces.size()); highs.reserve(3u * maker.pieces.size()); leasts.reserve(3u * maker.pieces.size()); mosts.reserve(3u * maker.pieces.size());
        for (const TableMaker::Placed &p : maker.pieces) {
            const double r = std::max(maker.bodyAll, maker.wheelReach) + std::max(p.box[0], p.box[1]) + maker.slack + 0.01;   // (a piece with no sure plane may ask for more room with a wheel)
            const double l[3] = {p.low.x - r, p.low.y - r, p.low.z - r}, h[3] = {p.high.x + r, p.high.y + r, p.high.z + r}; bool out = false; float lo[3], hi[3];
            const double far = maker.BoxReach(), least[3] = {p.boxLow.x - far, p.boxLow.y - far, p.boxLow.z - far}, most[3] = {p.boxHigh.x + far, p.boxHigh.y + far, p.boxHigh.z + far}; float from[3], to[3];
            for (int a = 0; a < 3; ++a) { lo[a] = float((l[a] - t.origin[a]) / BlockSize - 1.0e-3); hi[a] = float((h[a] - t.origin[a]) / BlockSize + 1.0e-3); from[a] = std::max(lo[a], float((least[a] - t.origin[a]) / BlockSize - 1.0e-3)); to[a] = std::min(hi[a], float((most[a] - t.origin[a]) / BlockSize + 1.0e-3)); out = out || to[a] < 0.0f || from[a] > float(t.size[a]); }
            if (out) continue;
            FillPiece f{}; const double c0[3] = {p.corner[0].x, p.corner[0].y, p.corner[0].z};
            for (int a = 0; a < 3; ++a) f.anchor[a] = std::int32_t(std::floor((c0[a] - t.origin[a]) / BlockSize));
            double extent = 0.0;
            for (int half = 0; half < 2; ++half) for (int i = 0; i < 3; ++i) { const TableMaker::V &v3 = p.reached[p.two ? half : 0][i]; const double c[3] = {v3.x, v3.y, v3.z}; for (int a = 0; a < 3; ++a) { const double v = c[a] - (t.origin[a] + double(BlockSize) * f.anchor[a]); f.corner[half][i][a] = float(v); extent = std::max(extent, std::fabs(v)); } }
            double offset = p.offset; const double normal[3] = {p.normal.x, p.normal.y, p.normal.z}; for (int a = 0; a < 3; ++a) offset -= normal[a] * (t.origin[a] + double(BlockSize) * f.anchor[a]);
            f.offset = float(offset); extent = std::max(extent, std::fabs(offset));
            f.normal[0] = float(p.normal.x); f.normal[1] = float(p.normal.y); f.normal[2] = float(p.normal.z);
            for (int k = 0; k < 2; ++k) { f.room[k] = float(p.room[k]) * 1.0000002f; f.box[k] = float(p.box[k]) * 1.0000002f; } f.extent = float(extent); f.kind = (p.two ? 1u : 0u) | (p.known ? 2u : 0u);
            pieces.push_back(f); lows.insert(lows.end(), lo, lo + 3); highs.insert(highs.end(), hi, hi + 3); leasts.insert(leasts.end(), from, from + 3); mosts.insert(mosts.end(), to, to + 3);
            kept.push_back(p);
        }
        maker.pieces.swap(kept); maker.flat.clear(); maker.named.clear();
        for (const TableMaker::Placed &p : maker.pieces) maker.AddBody(p);
        maker.AddNobody();   // (the last one)
        flat.swap(maker.flat); names.swap(maker.named);
        // the bins
        std::vector<std::uint32_t> count(std::size_t(bins[0]) * bins[1] * bins[2] + 1u, 0u);
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) { std::uint32_t sum = 0u; binFirst.resize(count.size()); for (std::size_t i = 0; i < count.size(); ++i) { binFirst[i] = sum; sum += count[i]; } binned.resize(sum); std::fill(count.begin(), count.end(), 0u); }
            for (std::uint32_t i = 0u; i < pieces.size(); ++i) {
                std::uint32_t a[3], b[3]; double n = 1.0;
                for (int k = 0; k < 3; ++k) { a[k] = std::uint32_t(std::max(0.0f, leasts[3u * i + k])) / Bin; b[k] = std::min(bins[k] - 1u, std::uint32_t(std::max(0.0f, mosts[3u * i + k])) / Bin); n *= double(b[k]) - a[k] + 1.0; }
                if (n > 4096.0) { if (pass == 0) large.push_back(i); continue; }
                for (std::uint32_t z = a[2]; z <= b[2]; ++z) for (std::uint32_t y = a[1]; y <= b[1]; ++y) for (std::uint32_t x = a[0]; x <= b[0]; ++x) { const std::size_t bin = x + bins[0] * (y + std::size_t(bins[1]) * z); if (pass == 1) binned[binFirst[bin] + count[bin]] = i; ++count[bin]; }
            }
        }
        faces = MakeFaces(packed, near.order, names); maker.faces.clear();
        good = true;
    }
    void Place(std::uint32_t at, std::int32_t (&xyz)[3]) const { const auto &s = maker.table.size; xyz[0] = std::int32_t(at % s[0]); xyz[1] = std::int32_t(at / s[0] % s[1]); xyz[2] = std::int32_t(at / s[0] / s[1]); }
    bool Rim(std::uint32_t at) const { std::int32_t p[3]; Place(at, p); const auto &s = maker.table.size; for (int a = 0; a < 3; ++a) if (p[a] <= 0 || p[a] + 1 >= std::int32_t(s[a])) return true; return false; }
    // The places at the rim stand for all that is outside of the region behind them, too (LookUp). Those behind which nothing is, no surface's box within TableMaker::Aside, are as good as empty: a car that has left the map goes on there.
    // The box is what the exact path asks first, and Aside is more than a car reaches from any of its points. At 0 of x and z all is refused: there is what is no number, too (a height that is none, LookUp sees itself).
    void Rims(const std::vector<MapAround::Box> &surfaces, std::vector<bool> &reached) const {
        const MapTable &t = maker.table; const auto &size = t.size;
        const auto mark = [&](std::int64_t x, std::int64_t y, std::int64_t z) { reached[std::size_t(x) + size[0] * (std::size_t(y) + std::size_t(size[1]) * std::size_t(z))] = true; };
        for (std::int64_t y = 0; y < size[1]; ++y) { for (std::int64_t z = 0; z < size[2]; ++z) mark(0, y, z); for (std::int64_t x = 0; x < size[0]; ++x) mark(x, y, 0); }
        for (const MapAround::Box &b : surfaces) {
            std::int64_t l[3], h[3];
            for (int a = 0; a < 3; ++a) {
                const double most = double(size[a]) - 1.0, from = std::floor((b.low[a] - TableMaker::Aside - t.origin[a]) / BlockSize - 1.0e-3), to = std::floor((b.high[a] + TableMaker::Aside - t.origin[a]) / BlockSize + 1.0e-3);
                l[a] = !(from > 0.0) ? 0 : std::int64_t(std::min(from, most)); h[a] = !(to < most) ? std::int64_t(most) : std::int64_t(std::max(to, 0.0));
            }
            for (std::int64_t z = l[2]; z <= h[2]; ++z) for (std::int64_t y = l[1]; y <= h[1]; ++y) {
                if (z == 0 || z + 1 == size[2] || y == 0 || y + 1 == size[1]) { for (std::int64_t x = l[0]; x <= h[0]; ++x) mark(x, y, z); continue; }
                if (l[0] == 0) mark(0, y, z);
                if (h[0] + 1 == size[0]) mark(h[0], y, z);
            }
        }
    }
    // The blocks that a piece reaches (as Candidates says it): all others are empty, and that is known without asking for them one by one.
    std::vector<bool> Reached() const {
        const auto &size = maker.table.size; std::vector<bool> reached(std::size_t(size[0]) * size[1] * size[2], false);
        for (std::size_t i = 0u; i < pieces.size(); ++i) {
            std::int64_t a[3], b[3];
            for (int k = 0; k < 3; ++k) { a[k] = std::max<std::int64_t>(0, std::int64_t(std::ceil(leasts[3u * i + k])) - 1); b[k] = std::min<std::int64_t>(std::int64_t(size[k]) - 1, std::int64_t(std::floor(mosts[3u * i + k]))); }
            for (std::int64_t z = a[2]; z <= b[2]; ++z) for (std::int64_t y = a[1]; y <= b[1]; ++y) for (std::int64_t x = a[0]; x <= b[0]; ++x) reached[std::size_t(x) + size[0] * (std::size_t(y) + std::size_t(size[1]) * std::size_t(z))] = true;
        }
        return reached;
    }
    // The pieces that reach a block, in their own order.
    void Candidates(std::uint32_t at, std::vector<std::uint32_t> &to) const {
        std::int32_t p[3]; Place(at, p); const std::size_t bin = p[0] / Bin + bins[0] * (p[1] / Bin + std::size_t(bins[1]) * (p[2] / Bin)); const std::size_t from = to.size();
        const auto take = [&](std::uint32_t i) { for (int a = 0; a < 3; ++a) if (mosts[3u * i + a] < float(p[a]) || leasts[3u * i + a] > float(p[a] + 1)) return; to.push_back(i); };
        for (std::uint32_t k = binFirst[bin]; k < binFirst[bin + 1u]; ++k) take(binned[k]);
        for (const std::uint32_t i : large) take(i);
        if (!large.empty()) std::sort(to.begin() + from, to.end());
    }
    // Of a crowded block (its: what Candidates says), to the end of 'to': where each of its coarse cells' names begin and where the last ones end, counted from here, and how many eights there are (CoarseCells + 2 words); those names, the pieces that a wheel whose center is in
    // the cell may reach; then the eights of a tree of all pieces, the top one first.
    // The tree is the body's: in such a block thousands of pieces are within its reach, and nearly all of them far from its box. An eight holds pieces or eights, and these are named by KidBit | their number.
    void Crowd(std::uint32_t at, const std::vector<std::uint32_t> &its, std::vector<std::uint32_t> &to) const {
        constexpr std::uint32_t Side = 1u << BodyBits;
        std::int32_t p[3]; Place(at, p); const std::size_t from = to.size(); to.resize(from + CoarseCells + 2u, 0u);
        const double most = std::max(maker.bodyAll, maker.wheelReach);
        const float less = float((most - maker.wheelReach) / BlockSize) - 1.0e-3f;   // (lows, highs: with the body's reach)
        const auto cells = [&](std::uint32_t i, const auto &each) {
            std::int32_t a[3], b[3];
            for (int k = 0; k < 3; ++k) { a[k] = std::max(0, std::int32_t(std::floor((lows[3u * i + k] + less - float(p[k])) * float(Side)))); b[k] = std::min(std::int32_t(Side) - 1, std::int32_t(std::floor((highs[3u * i + k] - less - float(p[k])) * float(Side)))); }
            for (std::int32_t z = a[2]; z <= b[2]; ++z) for (std::int32_t y = a[1]; y <= b[1]; ++y) for (std::int32_t x = a[0]; x <= b[0]; ++x) each(std::size_t(x) + Side * (std::size_t(y) + Side * std::size_t(z)));
        };
        std::uint32_t count[CoarseCells] = {}, next[CoarseCells];
        for (const std::uint32_t i : its) cells(i, [&](std::size_t c) { ++count[c]; });
        std::uint32_t sum = CoarseCells + 2u; for (std::uint32_t c = 0u; c < CoarseCells; ++c) { to[from + c] = next[c] = sum; sum += count[c]; }
        to[from + CoarseCells] = sum; to.resize(from + sum);
        for (const std::uint32_t i : its) cells(i, [&](std::size_t c) { to[from + next[c]++] = i; });
        // (a piece's box: no less than BoxOf has it)
        struct Leaf { std::uint32_t piece; std::uint32_t low[3], high[3]; };
        std::vector<Leaf> leaves; leaves.reserve(its.size());
        for (const std::uint32_t i : its) {
            Leaf l{i, {}, {}};
            for (int k = 0; k < 3; ++k) {
                const float low = (lows[3u * i + k] - float(p[k])) * BlockSize + float(most) + BoxAside, high = (highs[3u * i + k] - float(p[k])) * BlockSize - float(most) + BoxAside;
                l.low[k] = std::uint32_t(FillClamp(std::floor(low * StepsAMeter) - 1.0f, 0.0f, 511.0f)); l.high[k] = std::uint32_t(FillClamp(std::ceil(high * StepsAMeter) + 1.0f, 0.0f, 511.0f));
            }
            leaves.push_back(l);
        }
        const std::size_t eights = to.size();
        Eight(leaves, 0u, leaves.size(), to, eights);
        to[from + CoarseCells + 1u] = static_cast<std::uint32_t>((to.size() - eights) / EightWords);
    }
private:
    // An eight of these, and all that are below it.
    template <class Leaf> static std::uint32_t Eight(std::vector<Leaf> &leaves, std::size_t from, std::size_t end, std::vector<std::uint32_t> &to, std::size_t eights) {
        std::size_t each = 1u; while (each * 8u < end - from) each *= 8u;   // (full ones, but for the last)
        std::pair<std::size_t, std::size_t> parts[8] = {{from, end}}; std::uint32_t count = 1u;
        for (std::uint32_t k = 0u; k < count;) {
            const auto [a, b] = parts[k]; if (b - a <= each) { ++k; continue; }
            std::uint32_t low[3] = {~0u, ~0u, ~0u}, high[3] = {}; for (std::size_t i = a; i < b; ++i) for (int e = 0; e < 3; ++e) { const std::uint32_t twice = leaves[i].low[e] + leaves[i].high[e]; low[e] = std::min(low[e], twice); high[e] = std::max(high[e], twice); }
            int axis = 0; for (int e = 1; e < 3; ++e) if (high[e] - low[e] > high[axis] - low[axis]) axis = e;
            const std::size_t middle = a + ((b - a + each - 1u) / each + 1u) / 2u * each;   // (at least one of each, and the second has some left)
            std::nth_element(leaves.begin() + a, leaves.begin() + middle, leaves.begin() + b, [axis](const Leaf &l, const Leaf &r) { const std::uint32_t m = l.low[axis] + l.high[axis], n = r.low[axis] + r.high[axis]; return m != n ? m < n : l.piece < r.piece; });
            parts[k] = {a, middle}; parts[count++] = {middle, b};
        }
        const std::size_t at = to.size(); to.resize(at + EightWords);
        for (std::uint32_t k = 0u; k < 8u; ++k) {
            std::uint32_t name = NoPiece, low[3] = {511u, 511u, 511u}, high[3] = {};   // (no box meets that one)
            if (k < count) {
                for (std::size_t i = parts[k].first; i < parts[k].second; ++i) for (int e = 0; e < 3; ++e) { low[e] = std::min(low[e], leaves[i].low[e]); high[e] = std::max(high[e], leaves[i].high[e]); }
                name = each == 1u ? leaves[parts[k].first].piece : KidBit | Eight(leaves, parts[k].first, parts[k].second, to, eights);
            }
            to[at + k] = name; to[at + 8u + 2u * k] = low[0] | low[1] << 10u | low[2] << 20u; to[at + 9u + 2u * k] = high[0] | high[1] << 10u | high[2] << 20u | BoxHigh;
        }
        return static_cast<std::uint32_t>((at - eights) / EightWords);
    }
public:
};
// (the test's way, on the host) The pieces of a cell's list.
inline bool FillReaches(const FillLocal &t, const FillVec &low, const FillVec &high, float reach, float aside, int body) { for (int half = 0; half < ((t.kind & 1u) != 0u ? 2 : 1); ++half) if (FillNear(t, half, low, high, reach, aside, body)) return true; return false; }
inline void FillListOf(const MapFillPlan &plan, const std::vector<std::uint32_t> &candidates, const std::int32_t (&block)[3], bool body, std::uint32_t cell, std::vector<std::uint32_t> &list) {
    FillVec cl, ch, l, h; FillCoarse(body ? cell : FillCoarseOf(cell), plan.reach.slack, cl, ch); if (!body) FillFine(cell, plan.reach.slack, l, h);
    list.clear();
    for (const std::uint32_t i : candidates) {
        const FillLocal t = FillLocalOf(plan.pieces[i], block);
        if (body ? FillReaches(t, cl, ch, plan.reach.body, plan.reach.aside, 1) : FillReaches(t, cl, ch, plan.reach.wheel, 0.0f, 0) && FillReaches(t, l, h, plan.reach.wheel, 0.0f, 0)) list.push_back(i);
    }
}
// The square of how far a piece is from a point.
__host__ __device__ inline float FillFar(const FillLocal &t, const FillVec &from) {
    float far = 1.0e30f;
    for (int half = 0; half < ((t.kind & 1u) != 0u ? 2 : 1); ++half) { const FillVec by = FillClosest(from, t.corner[half][0], t.corner[half][1], t.corner[half][2]) - from; far = FillLeast(far, FillDot(by, by)); }
    return far;
}
// (the test's way, on the host) The planes of a cell of the body's, over its list.
inline FillFloor FillFloorOf(const MapFillPlan &plan, const std::vector<std::uint32_t> &list, const std::int32_t (&block)[3], std::uint32_t cell) {
    FillVec low, high; FillCoarse(cell, plan.reach.slack, low, high);
    return FillFloors([&](const auto &f) { for (const std::uint32_t i : list) f(FillLocalOf(plan.pieces[i], block)); }, low, high, plan.reach.slack);
}
}  // namespace nearlist
