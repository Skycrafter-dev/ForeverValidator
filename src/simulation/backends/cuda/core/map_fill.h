// Filling the map table (map_table.h) on the card: what a block's cells hold is worked out in floats relative to the block, the same on the host (tests) and on the card.
// The host makes the pieces once and names, for every block that is asked for, the pieces that can reach it; the card tests the cells.
#pragma once
#include <algorithm>
#include "simulation/backends/cuda/core/map_table.h"
#if !defined(__CUDACC__) && !defined(__HIPCC__) && !defined(__host__)
#define __host__
#define __device__
#endif
namespace nearlist {
constexpr std::uint32_t MostCandidates = 1024u;   // pieces that reach a block; one with more goes today's way everywhere
constexpr std::uint32_t CoarseCells = BodyCells, FinePerCoarse = WheelCells / BodyCells;
struct alignas(16) FillPiece {
    float corner[2][3][3];   // of its triangles, as far out as the exact test may see them (TableMaker::Placed::reached), from the anchor block's corner
    std::int32_t anchor[3];  // in blocks, from the table's origin
    float normal[3], offset, room[2], box[2], extent;   // (offset: of the plane, from the anchor block's corner; room, box: for a wheel and for the body)
    std::uint32_t kind;      // 1: two triangles, 2: its plane is known
    std::uint32_t more;      // what its entry in a body's list has in its highest bits (TableMaker::Entry)
};
static_assert(sizeof(FillPiece) == 128u);
struct FillWanted { std::uint32_t at, first, count, number; };   // a block: its place in the index, its candidates, its number among the blocks (one that no piece reaches is EmptyBlock)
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
struct FillLocal { FillVec corner[2][3], normal; float offset, room[2], box[2], pad; std::uint32_t kind, more; };
__host__ __device__ inline FillLocal FillLocalOf(const FillPiece &p, const std::int32_t (&block)[3]) {
    FillLocal l;
    const FillVec by = {static_cast<float>(p.anchor[0] - block[0]) * BlockSize, static_cast<float>(p.anchor[1] - block[1]) * BlockSize, static_cast<float>(p.anchor[2] - block[2]) * BlockSize};
    for (int half = 0; half < 2; ++half) for (int i = 0; i < 3; ++i) l.corner[half][i] = FillVec{p.corner[half][i][0], p.corner[half][i][1], p.corner[half][i][2]} + by;
    l.normal = {p.normal[0], p.normal[1], p.normal[2]}; l.offset = p.offset + FillDot(l.normal, by); l.kind = p.kind; l.more = p.more; for (int k = 0; k < 2; ++k) { l.room[k] = p.room[k]; l.box[k] = p.box[k]; }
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
__host__ __device__ inline void FillFine(std::uint32_t c, float slack, FillVec &low, FillVec &high) { constexpr std::uint32_t m = (1u << WheelBits) - 1u; FillCell(c & m, c >> WheelBits & m, c >> 2u * WheelBits, BlockSize / (m + 1u), slack, low, high); }
__host__ __device__ inline std::uint32_t FillCoarseOf(std::uint32_t c) {   // the coarse cell of a fine one
    constexpr std::uint32_t m = (1u << WheelBits) - 1u, s = WheelBits - BodyBits;
    return (c & m) >> s | ((c >> WheelBits & m) >> s) << BodyBits | (c >> 2u * WheelBits) >> s << 2u * BodyBits;
}
// How far a piece reaches along n, with all that anything of it can be touched from.
__host__ __device__ inline float FillTop(const FillLocal &t, const FillVec &n, float slack) {
    float most = FillMost(FillDot(n, t.corner[0][0]), FillMost(FillDot(n, t.corner[0][1]), FillDot(n, t.corner[0][2])));
    if ((t.kind & 1u) != 0u) most = FillMost(most, FillMost(FillDot(n, t.corner[1][0]), FillMost(FillDot(n, t.corner[1][1]), FillDot(n, t.corner[1][2]))));
    return most + (t.box[1] + t.pad + slack);
}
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
// The planes of a cell of the body's, as TableMaker::Floors chooses them, of fewer. each(f): f(piece) for all of its list; low, high: the cell.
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

// The host's part: the pieces round the run, and which of them reach a block.
struct MapFillPlan {
    TableMaker maker;   // (its pieces, index and reaches; its own cells stay empty)
    std::vector<FillPiece> pieces; std::vector<Named> names; std::vector<MapFace> faces; std::vector<FlatPiece> flat;
    FillReach reach{};
    std::uint32_t bins[3]{}; std::vector<std::uint32_t> binFirst, binned, large;
    static constexpr std::uint32_t Bin = 4u;   // blocks
    std::vector<float> lows, highs;   // of the pieces, grown, in blocks from the origin
    bool good = false;
    // region: TableMaker::Prepare.
    void Prepare(const void *packed, const Built &near, const Car &car, const double *region) {
        maker.Prepare(packed, near, car, region);
        if (!maker.good) return;
        MapTable &t = maker.table;
        reach = {float(maker.wheelReach) * 1.0000002f, float(maker.bodyAll) * 1.0000002f, float(maker.bodyAside) * 1.0000002f, float(maker.slack) + 1.0e-6f};
        for (int a = 0; a < 3; ++a) bins[a] = (t.size[a] + Bin - 1u) / Bin;
        std::vector<TableMaker::Placed> kept; kept.reserve(maker.pieces.size()); pieces.reserve(maker.pieces.size()); lows.reserve(3u * maker.pieces.size()); highs.reserve(3u * maker.pieces.size());
        for (const TableMaker::Placed &p : maker.pieces) {
            const double r = std::max(maker.bodyAll, maker.wheelReach) + p.box[1] + maker.slack + 0.01;
            const double l[3] = {p.low.x - r, p.low.y - r, p.low.z - r}, h[3] = {p.high.x + r, p.high.y + r, p.high.z + r}; bool out = false; float lo[3], hi[3];
            for (int a = 0; a < 3; ++a) { lo[a] = float((l[a] - t.origin[a]) / BlockSize - 1.0e-3); hi[a] = float((h[a] - t.origin[a]) / BlockSize + 1.0e-3); out = out || hi[a] < 0.0f || lo[a] > float(t.size[a]); }
            if (out) continue;
            FillPiece f{}; const double c0[3] = {p.corner[0].x, p.corner[0].y, p.corner[0].z};
            for (int a = 0; a < 3; ++a) f.anchor[a] = std::int32_t(std::floor((c0[a] - t.origin[a]) / BlockSize));
            double extent = 0.0;
            for (int half = 0; half < 2; ++half) for (int i = 0; i < 3; ++i) { const TableMaker::V &v3 = p.reached[p.two ? half : 0][i]; const double c[3] = {v3.x, v3.y, v3.z}; for (int a = 0; a < 3; ++a) { const double v = c[a] - (t.origin[a] + double(BlockSize) * f.anchor[a]); f.corner[half][i][a] = float(v); extent = std::max(extent, std::fabs(v)); } }
            double offset = p.offset; const double normal[3] = {p.normal.x, p.normal.y, p.normal.z}; for (int a = 0; a < 3; ++a) offset -= normal[a] * (t.origin[a] + double(BlockSize) * f.anchor[a]);
            f.offset = float(offset); extent = std::max(extent, std::fabs(offset));
            f.normal[0] = float(p.normal.x); f.normal[1] = float(p.normal.y); f.normal[2] = float(p.normal.z);
            for (int k = 0; k < 2; ++k) { f.room[k] = float(p.room[k]) * 1.0000002f; f.box[k] = float(p.box[k]) * 1.0000002f; } f.extent = float(extent); f.kind = (p.two ? 1u : 0u) | (p.known ? 2u : 0u);
            pieces.push_back(f); lows.insert(lows.end(), lo, lo + 3); highs.insert(highs.end(), hi, hi + 3);
            kept.push_back(p);
        }
        maker.pieces.swap(kept); for (std::uint32_t i = 0u; i < pieces.size(); ++i) pieces[i].more = maker.Entry(i) & ~0x07ffffffu; maker.flat.clear(); maker.named.clear();
        for (const TableMaker::Placed &p : maker.pieces) maker.AddBody(p);
        maker.AddNobody();   // (the last one)
        flat.swap(maker.flat); names.swap(maker.named);
        // the bins
        std::vector<std::uint32_t> count(std::size_t(bins[0]) * bins[1] * bins[2] + 1u, 0u);
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) { std::uint32_t sum = 0u; binFirst.resize(count.size()); for (std::size_t i = 0; i < count.size(); ++i) { binFirst[i] = sum; sum += count[i]; } binned.resize(sum); std::fill(count.begin(), count.end(), 0u); }
            for (std::uint32_t i = 0u; i < pieces.size(); ++i) {
                std::uint32_t a[3], b[3]; double n = 1.0;
                for (int k = 0; k < 3; ++k) { a[k] = std::uint32_t(std::max(0.0f, lows[3u * i + k])) / Bin; b[k] = std::min(bins[k] - 1u, std::uint32_t(std::max(0.0f, highs[3u * i + k])) / Bin); n *= double(b[k]) - a[k] + 1.0; }
                if (n > 4096.0) { if (pass == 0) large.push_back(i); continue; }
                for (std::uint32_t z = a[2]; z <= b[2]; ++z) for (std::uint32_t y = a[1]; y <= b[1]; ++y) for (std::uint32_t x = a[0]; x <= b[0]; ++x) { const std::size_t bin = x + bins[0] * (y + std::size_t(bins[1]) * z); if (pass == 1) binned[binFirst[bin] + count[bin]] = i; ++count[bin]; }
            }
        }
        MakeFaces(packed, near);
        good = true;
    }
    // Both faces of each piece, and of the one that nothing meets.
    void MakeFaces(const void *packed, const Built &near) {
        const auto *const base = static_cast<const std::byte *>(packed); const auto &h = *static_cast<const CudaPackedSceneHeader *>(packed);
        const auto *surfaces = reinterpret_cast<const CudaSceneSurface *>(base + h.surfaces.offset); const auto *places = reinterpret_cast<const CudaSceneSurfacePlace *>(base + h.surfacePlaces.offset);
        const auto *leaves = reinterpret_cast<const CudaSceneMeshLeaf *>(base + h.meshLeaves.offset); const auto *materials = reinterpret_cast<const std::uint32_t *>(base + h.materials.offset);
        const auto turned = [](float v, bool by) { std::uint32_t bits; std::memcpy(&bits, &v, 4u); bits ^= by ? 1u << 31u : 0u; std::memcpy(&v, &bits, 4u); return v; };
        faces.assign(names.size(), MapFace{});
        std::uint32_t last = NoSurface, what = 0u;
        for (std::size_t i = 0u; i < names.size(); ++i) {
            const std::uint32_t surface = names[i].surface, cell = names[i].cell; if (surface == NoSurface) continue;
            const CudaSceneSurface &s = surfaces[surface]; const CudaSceneSurfacePlace &p = places[surface]; const CudaSceneMeshLeaf &leaf = leaves[cell];
            if (surface != last) { last = surface; what = StandsStraight(p); }
            MapFace &f = faces[i];
            const auto put = [&](float (&to)[3], const GmVec3 &v, std::uint32_t signs) { to[0] = turned(v.x, (signs & 1u) != 0u); to[1] = v.y; to[2] = turned(v.z, (signs & 2u) != 0u); };
            put(f.corner0, leaf.vertices[0], what); put(f.corner1, leaf.vertices[1], what); put(f.corner2, leaf.vertices[2], what); put(f.ownCenter, leaf.bounds.center, what); put(f.ownHalf, leaf.bounds.halfExtents, 0u);
            put(f.at, p.localToWorld.translation, 0u); put(f.center, p.worldBounds.center, 0u); put(f.half, p.worldBounds.halfExtents, 0u);
            const std::uint32_t local = static_cast<std::uint16_t>(leaf.material), material = local < s.materialCount ? materials[s.firstMaterial + local] : static_cast<std::uint32_t>(EPlugSurfaceMaterialId_Concrete);
            f.what = (material < 256u ? what : 0u) | (material & 255u) << 8u | (p.contactRank >> 29u == 0u ? 1u << 16u : 0u);
            f.record = near.order[surface] + cell; f.surface = surface; f.actor = p.actorIndex; f.cell = cell;
        }
    }
    void Place(std::uint32_t at, std::int32_t (&xyz)[3]) const { const auto &s = maker.table.size; xyz[0] = std::int32_t(at % s[0]); xyz[1] = std::int32_t(at / s[0] % s[1]); xyz[2] = std::int32_t(at / s[0] / s[1]); }
    bool Rim(std::uint32_t at) const { std::int32_t p[3]; Place(at, p); const auto &s = maker.table.size; for (int a = 0; a < 3; ++a) if (p[a] <= 0 || p[a] + 1 >= std::int32_t(s[a])) return true; return false; }
    // The blocks that a piece reaches (as Candidates says it): all others are empty, and that is known without asking for them one by one.
    std::vector<bool> Reached() const {
        const auto &size = maker.table.size; std::vector<bool> reached(std::size_t(size[0]) * size[1] * size[2], false);
        for (std::size_t i = 0u; i < pieces.size(); ++i) {
            std::int64_t a[3], b[3];
            for (int k = 0; k < 3; ++k) { a[k] = std::max<std::int64_t>(0, std::int64_t(std::ceil(lows[3u * i + k])) - 1); b[k] = std::min<std::int64_t>(std::int64_t(size[k]) - 1, std::int64_t(std::floor(highs[3u * i + k]))); }
            for (std::int64_t z = a[2]; z <= b[2]; ++z) for (std::int64_t y = a[1]; y <= b[1]; ++y) for (std::int64_t x = a[0]; x <= b[0]; ++x) reached[std::size_t(x) + size[0] * (std::size_t(y) + std::size_t(size[1]) * std::size_t(z))] = true;
        }
        return reached;
    }
    // The pieces that reach a block, in their own order.
    void Candidates(std::uint32_t at, std::vector<std::uint32_t> &to) const {
        std::int32_t p[3]; Place(at, p); const std::size_t bin = p[0] / Bin + bins[0] * (p[1] / Bin + std::size_t(bins[1]) * (p[2] / Bin)); const std::size_t from = to.size();
        const auto take = [&](std::uint32_t i) { for (int a = 0; a < 3; ++a) if (highs[3u * i + a] < float(p[a]) || lows[3u * i + a] > float(p[a] + 1)) return; to.push_back(i); };
        for (std::uint32_t k = binFirst[bin]; k < binFirst[bin + 1u]; ++k) take(binned[k]);
        for (const std::uint32_t i : large) take(i);
        if (!large.empty()) std::sort(to.begin() + from, to.end());
    }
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
// (the test's way, on the host) The planes of a cell of the body's, over its list.
inline FillFloor FillFloorOf(const MapFillPlan &plan, const std::vector<std::uint32_t> &list, const std::int32_t (&block)[3], std::uint32_t cell) {
    FillVec low, high; FillCoarse(cell, plan.reach.slack, low, high);
    return FillFloors([&](const auto &f) { for (const std::uint32_t i : list) f(FillLocalOf(plan.pieces[i], block)); }, low, high, plan.reach.slack);
}
}  // namespace nearlist
