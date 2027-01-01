// Generated from src/simulation/backends/cuda/core/map_table.h by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The map table (maptable.md): which triangles a wheel can touch whose center is in a cell of the world, and which flat pieces the car's body can reach from a cell of its middle.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>
#include "simulation/backends/hip/generated/core/near_scene.h"
namespace nearlist {
struct TableMaker {
    struct V { double x, y, z; };
    static constexpr double Aside = 8.0;   // (more than a car reaches from the point whose block it asks)
    static V Minus(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
    static V Plus(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
    static V Times(V a, double s) { return {a.x * s, a.y * s, a.z * s}; }
    static double Dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    static V Cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
    static double Length(V a) { return std::sqrt(Dot(a, a)); }
    struct Placed { V corner[4], reached[2][3]; V low, high, normal; double offset, room[2], box[2], turn, edge; std::uint32_t surface, cell[2]; bool two, known; V boxLow, boxHigh; };   // (boxLow, boxHigh: the mesh's own boxes of its triangles, in the world; a piece in the world; turn: the angle between its plane and the one that the exact test sees, in the space where a shape is a ball; edge: how far beside itself it can be seen, but for that angle; reached: its triangles with their tips as far out as the exact test can see them; room, box: how far off a contact can be from its plane and from itself, for a wheel and for the body; known: its plane)
    std::vector<Placed> pieces;
    MapTable table{};
    std::vector<std::uint32_t> bricks, wanted, wheelCells, lists, bodyLists; std::vector<BodyCell> bodyCells; std::vector<PieceBox> boxes; std::vector<Named> named; std::vector<MapFace> faces; std::vector<FlatPiece> flat;
    std::map<std::vector<std::uint32_t>, std::uint32_t> wheelLists;
    std::vector<std::uint32_t> ofBlock;
    double turned = 0.0, wide[2] = {}, aspects = 0.0; double wheelReach = 0.0, bodyAll = 0.0, bodyAside = 0.0, slack = 0.0, added = 0.0; bool good = false;

    static V Closest(V p, V a, V b, V c) {
        const V ab = Minus(b, a), ac = Minus(c, a), ap = Minus(p, a); const double d1 = Dot(ab, ap), d2 = Dot(ac, ap); if (d1 <= 0 && d2 <= 0) return a;
        const V bp = Minus(p, b); const double d3 = Dot(ab, bp), d4 = Dot(ac, bp); if (d3 >= 0 && d4 <= d3) return b;
        const double vc = d1 * d4 - d3 * d2; if (vc <= 0 && d1 >= 0 && d3 <= 0) return d1 - d3 > 0 ? Plus(a, Times(ab, d1 / (d1 - d3))) : a;
        const V cp = Minus(p, c); const double d5 = Dot(ab, cp), d6 = Dot(ac, cp); if (d6 >= 0 && d5 <= d6) return c;
        const double vb = d5 * d2 - d1 * d6; if (vb <= 0 && d2 >= 0 && d6 <= 0) return d2 - d6 > 0 ? Plus(a, Times(ac, d2 / (d2 - d6))) : a;
        const double va = d3 * d6 - d5 * d4; if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) return (d4 - d3) + (d5 - d6) > 0 ? Plus(b, Times(Minus(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6)))) : b;
        const double n = va + vb + vc; return n != 0 ? Plus(a, Plus(Times(ab, vb / n), Times(ac, vc / n))) : a;
    }
    // Whether a triangle is farther from a box than 'reach' for certain: a plane is found that has the triangle on its one side and the box, grown by the reach, on the other.
    static bool Apart(const V (&t)[3], V low, V high, double reach) {
        double gap2 = 0.0;
        for (int a = 0; a < 3; ++a) { const auto at = [&](const V &v) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }; const double l = std::fmin(at(t[0]), std::fmin(at(t[1]), at(t[2]))), h = std::fmax(at(t[0]), std::fmax(at(t[1]), at(t[2]))), g = std::fmax(0.0, std::fmax(l - at(high), at(low) - h)); gap2 += g * g; }
        if (gap2 > reach * reach) return true;
        V p = Times(Plus(low, high), 0.5);
        const auto clamp = [](double v, double l, double h) { return v < l ? l : v > h ? h : v; };
        for (int turn = 0; turn < 24; ++turn) {
            const V q = Closest(p, t[0], t[1], t[2]), b = {clamp(q.x, low.x, high.x), clamp(q.y, low.y, high.y), clamp(q.z, low.z, high.z)}, d = Minus(q, b); const double far = Length(d);
            if (far <= reach) return false;
            const V u = Times(d, 1.0 / far); const double box = std::fmax(u.x * low.x, u.x * high.x) + std::fmax(u.y * low.y, u.y * high.y) + std::fmax(u.z * low.z, u.z * high.z), least = std::fmin(Dot(u, t[0]), std::fmin(Dot(u, t[1]), Dot(u, t[2])));
            if (least - box > reach) return true;
            p = b;
        }
        return false;
    }
    // region: low x y z, high x y z of the part of the world that the table is for, whole blocks, or null for all of it. A surface whose box is farther than a car reaches is left out: the exact path asks for the boxes, too.
    // The exact test asks first whether the shape's box, along the mesh's axes, meets the triangle's own one: what lies farther from that than a shape's box goes is no contact, whatever rounding does to the triangle.
    // (That matters for thin triangles, of whose 'box' nothing is known: 1,000,000 m. A map had hundreds of them, in every block's lists.) With a surface that is not only turned nothing is said.
    static void Boxes(const HipPackedSceneHeader &h, const void *packed, const GmIso4 &w, Placed &t) {
        const auto *leaves = reinterpret_cast<const HipSceneMeshLeaf *>(static_cast<const char *>(packed) + h.meshLeaves.offset); const auto &r = w.rotation;
        const double axes[3][3] = {{r.basisX.x, r.basisX.y, r.basisX.z}, {r.basisY.x, r.basisY.y, r.basisY.z}, {r.basisZ.x, r.basisZ.y, r.basisZ.z}}, at[3] = {w.translation.x, w.translation.y, w.translation.z};
        bool turned = true;
        for (int a = 0; a < 3; ++a) for (int b = a; b < 3; ++b) { double dot = 0.0; for (int k = 0; k < 3; ++k) dot += axes[a][k] * axes[b][k]; turned = turned && std::fabs(dot - (a == b ? 1.0 : 0.0)) < 1.0e-3; }
        double low[3] = {1e30, 1e30, 1e30}, high[3] = {-1e30, -1e30, -1e30};
        for (int half = 0; half < (t.two ? 2 : 1); ++half) {
            const GmBoxAligned &box = leaves[t.cell[half]].bounds; const double center[3] = {box.center.x, box.center.y, box.center.z}, wide[3] = {box.halfExtents.x, box.halfExtents.y, box.halfExtents.z};
            for (int k = 0; k < 3; ++k) {
                double middle = at[k], out = 0.0, sizes = std::fabs(at[k]); for (int a = 0; a < 3; ++a) { middle += axes[a][k] * center[a]; out += std::fabs(axes[a][k] * wide[a]); sizes += std::fabs(at[a]) + std::fabs(center[a]) + std::fabs(wide[a]); }
                out += 1.0e-5 + 4.0e-6 * sizes;   // (floats: a place there and back and the box's own ends, some ten roundings of 6e-8 of what goes in)
                low[k] = std::fmin(low[k], middle - out); high[k] = std::fmax(high[k], middle + out);
            }
        }
        t.boxLow = {low[0], low[1], low[2]}; t.boxHigh = {high[0], high[1], high[2]};
        if (!turned || !(low[0] <= high[0] && low[1] <= high[1] && low[2] <= high[2])) { t.boxLow = {-1e30, -1e30, -1e30}; t.boxHigh = {1e30, 1e30, 1e30}; }
    }
    // How far from a cell's point the box of a shape goes, in any direction: its center's way from there, and the diagonal of its box along the mesh's axes. That one is made of the radii turned into them, each side no
    // longer than the radii's own diagonal, 1.7321 times the widest: so at most 3 times that from its middle to a corner.
    double BoxReach() const { return bodyAside + 3.001 * std::fmax(wheelReach, std::fmax(wide[0], wide[1])) + slack + 0.01; }
    void Prepare(const void *packed, const Built &near, const Car &car, const double *region = nullptr) {
        const auto &h = *static_cast<const HipPackedSceneHeader *>(packed); const auto *places = reinterpret_cast<const HipSceneSurfacePlace *>(static_cast<const char *>(packed) + h.surfacePlaces.offset);
        const auto *all = reinterpret_cast<const Piece *>(near.nodes.data());
        if (!near.good || near.root == NoNode) return;
        V low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30}; double most = 0.0;
        double aspect = 1.0, flatWheel = 1.0; for (int j = 0; j < 4; ++j) { const float *q = car.shape[car.hot.shape[j]].radius; const double l = std::fmin(q[0], std::fmin(q[1], q[2])); flatWheel = std::fmin(car.flatness, std::fmax(flatWheel, double(q[0]) * q[1] * q[2] / (l * l * l) * 1.0001)); }
        for (int j = 0; j < 1; ++j) for (const Shape &s : car.shape) aspect = std::fmax(aspect, std::fmax(s.radius[0], std::fmax(s.radius[1], s.radius[2])) / std::fmax(1.0e-3f, std::fmin(s.radius[0], std::fmin(s.radius[1], s.radius[2]))));
        // For a thin triangle's sides, in the space where a shape is a ball: how much longer the product of two of them gets by that than the triangle's area, at the most, whichever way it lies: |S u| |S v| det S^-1 / |S^-1 n| over all u, v in the plane of n.
        for (int j = 0; j < 8; ++j) {
            const float *q = car.shape[car.hot.shape[j]].radius; const double r[3] = {q[0], q[1], q[2]}; double most = 0.0; const int k = j < 4 ? 0 : 1;
            for (int a = 0; a <= 90; ++a) for (int b = 0; b <= 90; ++b) {   // (degrees; an ellipsoid is the same in all eight corners of its space)
                const double up = a * 3.14159265358979 / 180.0, way = b * 3.14159265358979 / 180.0; const V n = {std::sin(up) * std::cos(way), std::cos(up), std::sin(up) * std::sin(way)}, e = {std::cos(up) * std::cos(way), -std::sin(up), std::cos(up) * std::sin(way)}, f = Cross(n, e);
                const V se = {e.x / r[0], e.y / r[1], e.z / r[2]}, sf = {f.x / r[0], f.y / r[1], f.z / r[2]}; const double A = Dot(se, se), B = Dot(se, sf), C = Dot(sf, sf);
                most = std::fmax(most, (0.5 * (A + C) + std::sqrt(0.25 * (A - C) * (A - C) + B * B)) * r[0] * r[1] * r[2] / Length({n.x * r[0], n.y * r[1], n.z * r[2]}));
            }
            const double W = std::fmax(r[0], std::fmax(r[1], r[2])); wide[k] = std::fmax(wide[k], W); aspects = std::fmax(aspects, W / std::fmin(r[0], std::fmin(r[1], r[2]))); turned = std::fmax(turned, 1.02 * most);
        }
        std::vector<std::pair<std::uint32_t, std::uint32_t>> todo{{near.root, NoSurface}};
        while (!todo.empty()) {
            const auto [at, of] = todo.back(); todo.pop_back(); const Node &node = near.nodes[at];
            for (int k = 0; k < 8; ++k) {
                const std::uint32_t child = node.child[k]; if (child == NoNode) continue;
                if (region != nullptr && of == NoSurface && (node.lowX[k] > region[3] + Aside || node.lowY[k] > region[4] + Aside || node.lowZ[k] > region[5] + Aside || node.highX[k] < region[0] - Aside || node.highY[k] < region[1] - Aside || node.highZ[k] < region[2] - Aside)) continue;
                const std::uint32_t surface = of == NoSurface ? node.surface[k] : of;
                if ((child & LeafBit) == 0u) { todo.push_back({child, surface}); continue; }
                const Piece &p = all[child & ~LeafBit]; const GmIso4 &w = places[surface].localToWorld; const auto &r = w.rotation; Placed t; t.surface = surface; t.cell[0] = p.cell; t.cell[1] = p.second; t.two = p.second != NoNode;
                double corners = 0.0;
                Boxes(h, packed, w, t);
                for (int i = 0; i < 4; ++i) { const GmVec3 &v = p.corners[i]; t.corner[i] = {double(r.basisX.x) * v.x + double(r.basisY.x) * v.y + double(r.basisZ.x) * v.z + w.translation.x, double(r.basisX.y) * v.x + double(r.basisY.y) * v.y + double(r.basisZ.y) * v.z + w.translation.y, double(r.basisX.z) * v.x + double(r.basisY.z) * v.y + double(r.basisZ.z) * v.z + w.translation.z}; corners = std::fmax(corners, std::fabs(v.x) + std::fabs(v.y) + std::fabs(v.z)); }
                t.low = t.high = t.corner[0];
                for (int i = 1; i < 4; ++i) { const V &v = t.corner[i]; t.low = {std::fmin(t.low.x, v.x), std::fmin(t.low.y, v.y), std::fmin(t.low.z, v.z)}; t.high = {std::fmax(t.high.x, v.x), std::fmax(t.high.y, v.y), std::fmax(t.high.z, v.z)}; }
                if (Length(Minus(t.high, t.low)) < 400.0) {   // (a floor or a sky under the whole world says nothing about where cars drive)
                low = {std::fmin(low.x, t.low.x), std::fmin(low.y, t.low.y), std::fmin(low.z, t.low.z)}; high = {std::fmax(high.x, t.high.x), std::fmax(high.y, t.high.y), std::fmax(high.z, t.high.z)};
                }
                // How far from the piece, as it is here, the exact test can find a contact: a place in the ellipsoid that is so near to a triangle. It works on corners that its floats have moved (base), and the plane that it makes of
                // them goes through the first corner and past the others: the cross product of two edges is off by 2.5 epsilon of their lengths' product, so the normal by that over its sine, in a space where the ellipsoid is the unit
                // sphere: that makes at most 'flatness' of it (the volume ratio r1 r2 r3 / least^3), for the way across the plane. What it finds is over the triangle as that plane sees it (or on an edge of that), its tips included: 4 epsilon of the longest side over the sine of the tip's angle, out along the tip.
                constexpr double Epsilon = 1.1920928955078125e-7, Region = 3.0;
                const double spread = Length(Minus(t.high, t.low)), far = spread + 2.0 * Region, where = std::fmax(std::fabs(t.low.x), std::fabs(t.high.x)) + std::fmax(std::fabs(t.low.y), std::fabs(t.high.y)) + std::fmax(std::fabs(t.low.z), std::fabs(t.high.z)), moved = std::fabs(w.translation.x) + std::fabs(w.translation.y) + std::fabs(w.translation.z);
                double base = 4.0 * Epsilon * (1.0 + where + 6.0 * Region + 3.0 * moved) + 2.0 * (5.0e-5 * car.reach + 2.0e-6 * far + 21.0 * Epsilon * (2.0 * corners + far)) + 0.001;
                const V n = Cross(Minus(t.corner[1], t.corner[0]), Minus(t.corner[2], t.corner[0])); const double size = Length(n); t.normal = size > 1.0e-12 ? Times(n, 1.0 / size) : V{0, 0, 0}; t.offset = Dot(t.normal, t.corner[0]);
                // (a surface that stands straight: there and back is a change of places and signs, and only the sums round; near.cuh's PlacePiece has the same with a proof, twice over here)
                double across = 0.0, there = 0.0; for (int i = 0; i < 4; ++i) { const GmVec3 &v = p.corners[i]; there = std::fmax(there, std::fmax(std::fabs(v.x), std::fmax(std::fabs(v.y), std::fabs(v.z)))); } for (const double v : {t.low.x, t.low.y, t.low.z, t.high.x, t.high.y, t.high.z}) across = std::fmax(across, std::fabs(v));
                if (Straight(places[surface])) base = std::fmin(base, 2.0 * (0.875 * Epsilon * (2.0 * (across + far) + 12.0 * (far + there)) + 1.0e-5 * car.reach + 1.0e-5));
                // (each corner is rounded by itself, too, where it is brought into the shape's space: three products, two sums of them and the place added, u = 2^-24 each: at most u (5 |corner| + how far it is from the shape) in each of the three directions.
                // That turns the plane of a thin triangle by twice as much over its height; and what is a radius beside the triangle is off by that angle.)
                double farthest = 0.0; for (int i = 0; i < 4; ++i) { const GmVec3 &v = p.corners[i]; farthest = std::fmax(farthest, std::sqrt(double(v.x) * v.x + double(v.y) * v.y + double(v.z) * v.z)); }
                const double loose = 2.0 * 1.7321 * 0.5 * Epsilon * (5.0 * farthest + spread + 2.0 * wide[1]);
                double tilt = 0.0, tips = 0.0, angle = 0.0, swung = 0.0; t.low = {1e30, 1e30, 1e30}; t.high = {-1e30, -1e30, -1e30};
                for (int half = 0; half < (t.two ? 2 : 1); ++half) {
                    const V c[3] = {t.corner[0], t.corner[1 + half], t.corner[2 + half]}; const double a = Length(Minus(c[1], c[0])), b = Length(Minus(c[2], c[0])), longest = std::fmax(Length(Minus(c[2], c[1])), std::fmax(a, b)), area = Length(Cross(Minus(c[1], c[0]), Minus(c[2], c[0]))) + 1.0e-12, all = 4.0 * Epsilon * car.flatness * longest;
                    angle = std::fmax(angle, 2.75 * Epsilon * a * b / area); swung = std::fmax(swung, loose * longest / area); tilt = std::fmax(tilt, 2.5 * Epsilon * car.flatness * (longest + wide[1]) * a * b / area);
                    for (int i = 0; i < 3; ++i) {
                        const V u = Minus(c[i], c[(i + 1) % 3]), v = Minus(c[i], c[(i + 2) % 3]); const double lu = Length(u) + 1.0e-12, lv = Length(v) + 1.0e-12, sine = std::fmin(1.0, area / (lu * lv)), out = all / std::fmax(sine, 1.0e-9); V to = c[i];
                        if (sine > 0.1 || Dot(u, v) <= 0.0) tips = std::fmax(tips, sine > 0.1 ? out * aspect : 10.0 * all * aspect);   // (a wide one, or a corner of nearly 180 degrees: what is beyond it is beyond its neighbours)
                        else { const V way = Plus(Times(u, 1.0 / lu), Times(v, 1.0 / lv)); to = Plus(to, Times(way, std::fmin(out, 1.0e3) / Length(way))); tips = std::fmax(tips, all * aspect); }
                        t.reached[half][i] = to; t.low = {std::fmin(t.low.x, to.x), std::fmin(t.low.y, to.y), std::fmin(t.low.z, to.z)}; t.high = {std::fmax(t.high.x, to.x), std::fmax(t.high.y, to.y), std::fmax(t.high.z, to.z)};
                    }
                }
                const double fold = t.two ? std::fabs(Dot(t.normal, t.corner[3]) - t.offset) : 0.0;   // (the plane is the first triangle's)
                for (int k = 0; k < 2; ++k) { const double part = k == 0 ? flatWheel / car.flatness : 1.0; t.room[k] = base + tilt * part + swung * wide[k] + fold; t.box[k] = base + (tilt * aspect + tips) * part; if (!(t.box[k] < 1.0e6)) t.box[k] = 1.0e6; }   // (along the plane a length is up to 'aspect' longer than the way across it)
                t.turn = 1.1 * (angle * turned + swung * aspects); t.edge = base + tips;
                // (A sphere is asked with the mesh's own normal, which may be another than the triangle's, by as much as Piece::bends says: the plane through the first corner that it stands on is off by that turn times the way from there,
                // at the triangle's corners and at the sphere's center, and so is the foot that is asked whether it lies within the edges.)
                const float own = [&] { const std::uint32_t half = p.bends << 16u; float v; std::memcpy(&v, &half, 4); return v; }();
                for (int k = 0; k < 2; ++k) if ((car.plain >> 8u & (k == 0 ? 15u : 240u)) != 0u) { const double off = 2.0 * own * (spread + 2.0 * wide[k]); t.room[k] += off; t.box[k] += off; t.edge += off; t.turn += 1.1 * own * aspects; }
                t.known = size > 1.0e-9 && t.room[1] < 8.0 && t.turn < TurnLeast * 256.0 * 1.15 && t.edge < 0.5;   // (else nothing is known of the plane)
                if (!t.known) { t.normal = {0, 0, 0}; t.offset = 0.0; }
                pieces.push_back(t);
            }
        }
        if (!(low.x <= high.x)) return;
        for (const double v : {low.x, low.y, low.z, high.x, high.y, high.z}) most = std::fmax(most, std::fabs(v));
        if (region != nullptr) for (int a = 0; a < 6; ++a) most = std::fmax(most, std::fabs(region[a]));   // (there are cars on a floor under the whole world, too)
        // (what floats can be off by, u = 2^-24, where a shape's place is taken against a plane: n . t, three products and two sums, 3 u |n| |t|, less n . point, rounded once and once more, and |t| <= 1.74 'most': together less than 9 u 'most'. A place in the world itself: 5 u 'most', and the boxes' steps.)
        added = 9.0 * 5.97e-8 * (most + 10.0); slack = 0.002 + 1.0e-6 * most;
        const double lows[3] = {low.x, low.y, low.z}, highs[3] = {high.x, high.y, high.z}; std::uint64_t number = 1u;
        for (int a = 0; a < 3; ++a) { if (region != nullptr) { table.origin[a] = static_cast<float>(region[a]); table.size[a] = static_cast<std::uint32_t>((region[3 + a] - region[a]) / BlockSize + 0.5); number *= table.size[a]; continue; } table.origin[a] = static_cast<float>((std::floor(lows[a] / BlockSize) - 2.0) * BlockSize); table.size[a] = static_cast<std::uint32_t>((std::floor(highs[a] / BlockSize) + 3.0) - table.origin[a] / BlockSize); number *= table.size[a]; }
        if (number > 1u << 26u) return;   // (too large a place for one index)
        const auto &hot = car.hot; double l[3] = {1e30, 1e30, 1e30}, u[3] = {-1e30, -1e30, -1e30};
        for (int j = 0; j < 8; ++j) { if (!ShapeThere(car, j)) continue; const Shape &s = car.shape[hot.shape[j]]; double r = std::fmax(s.radius[0], std::fmax(s.radius[1], s.radius[2])); if ((car.plain >> (8 + j) & 1u) != 0u) r = std::fmax(r, r * r);   // (a sphere: as far as MakeCar says)
            if (j < 4) wheelReach = std::fmax(wheelReach, r); else { for (int a = 0; a < 3; ++a) { l[a] = std::fmin(l[a], double(s.low[a])); u[a] = std::fmax(u[a], double(s.high[a])); } } }
        if (!(l[0] <= u[0])) return;   // (nothing but wheels)
        for (int a = 0; a < 3; ++a) table.middle[a] = static_cast<float>(0.5 * (l[a] + u[a]));
        for (int j = 4; j < 8; ++j) { if (!ShapeThere(car, j)) continue; const Shape &s = car.shape[hot.shape[j]]; double d2 = 0.0, most = 0.0;   // (the farthest place of the ellipsoid from 'middle': along every direction u its center's and the root of u . support u; directions 0.9 degrees apart miss less than 1/3 mm)
            for (int p = 0; p <= 200; ++p) for (int q = 0; q < 400; ++q) {
                const double up = 3.14159265358979 * p / 200.0, turn = 3.14159265358979 * q / 200.0, u[3] = {std::sin(up) * std::cos(turn), std::cos(up), std::sin(up) * std::sin(turn)}; const float *g = s.support;
                double at = 0.0; for (int a = 0; a < 3; ++a) at += u[a] * (0.5 * (double(s.low[a]) + s.high[a]) - table.middle[a]);
                most = std::fmax(most, at + std::sqrt(std::fmax(0.0, g[0] * u[0] * u[0] + g[1] * u[1] * u[1] + g[2] * u[2] * u[2] + g[3] * u[0] * u[1] + g[4] * u[1] * u[2] + g[5] * u[2] * u[0])));
            }
            bodyAll = std::fmax(bodyAll, most + 0.001); for (int a = 0; a < 3; ++a) { const double d = 0.5 * (double(s.low[a]) + s.high[a]) - table.middle[a]; d2 += d * d; } bodyAside = std::fmax(bodyAside, std::sqrt(d2) + 0.001); }
        for (int j = 0; j < 8; ++j) { const float *q = car.shape[hot.shape[j]].radius; const double W = std::fmax(q[0], std::fmax(q[1], q[2])), w = std::fmin(q[0], std::fmin(q[1], q[2])); if ((18.0 + 42.0 * W / w) * 5.97e-8 * W * W > 1.0e-4) return; }   // (Rounding in map_sieve.cuh)
        wheelReach += 0.001; bodyAll += BodyRoom;
        bricks.assign(number, 0u); wanted.assign(1u + WantedMost, 0u); wheelCells.assign(2u * WheelCells, TooMany << 24u); bodyCells.assign(2u * BodyCells, BodyCell{{{0, 0, 0, 1}, {0, 0, 0, 1}}, TooMany << 24u, 0u, {}}); ofBlock.assign(2u, 0u);
        if (region == nullptr) for (const Placed &t : pieces) AddBody(t);
        AddNobody();
        lists.assign(4u, nobody); bodyLists.assign(8u, nobody); boxes.assign(8u, {BoxHigh - (1u << 20u | 1u << 10u | 1u), BoxHigh});
        faces = MakeFaces(packed, near.order, named);
        good = true;
    }
    static void Sides(const Placed &t, int half, V (&to)[3]) { for (int i = 0; i < 3; ++i) to[i] = t.reached[half][i]; }
    // (reach: of what is asked, from the point whose cell it is; aside: how far its center can be from that point: 0 for a wheel)
    bool NearTo(const Placed &t, int half, V low, V high, double reach, double aside, int body) const {
        V c[3]; Sides(t, half, c);
        if (t.known) { const V m = Times(Plus(low, high), 0.5), e = Minus(high, m); const double d = Dot(t.normal, m) - t.offset, ext = std::fabs(t.normal.x) * e.x + std::fabs(t.normal.y) * e.y + std::fabs(t.normal.z) * e.z; if (d + ext < -aside - t.room[body] || d - ext > reach + t.room[body]) return false; }
        return !Apart(c, low, high, reach + t.box[body]);
    }
    static bool Straight(const HipSceneSurfacePlace &place) {
        const GmMat3 &m = place.worldToLocal.rotation, &w = place.localToWorld.rotation; const GmVec3 &at = place.localToWorld.translation, &back = place.worldToLocal.translation;
        const float in[9] = {m.basisX.x, m.basisX.y, m.basisX.z, m.basisY.x, m.basisY.y, m.basisY.z, m.basisZ.x, m.basisZ.y, m.basisZ.z}, out[9] = {w.basisX.x, w.basisY.x, w.basisZ.x, w.basisX.y, w.basisY.y, w.basisZ.y, w.basisX.z, w.basisY.z, w.basisZ.z};
        for (int k = 0; k < 9; ++k) if (in[k] != out[k] || !(in[k] == 0.0f || std::fabs(in[k]) == 1.0f)) return false;
        for (int k = 0; k < 3; ++k) if (std::fabs(in[3 * k]) + std::fabs(in[3 * k + 1]) + std::fabs(in[3 * k + 2]) != 1.0f || std::fabs(in[k]) + std::fabs(in[3 + k]) + std::fabs(in[6 + k]) != 1.0f) return false;
        return back.x == -(in[0] * at.x + in[3] * at.y + in[6] * at.z) && back.y == -(in[1] * at.x + in[4] * at.y + in[7] * at.z) && back.z == -(in[2] * at.x + in[5] * at.y + in[8] * at.z);
    }
    // The planes of a cell of the body's (BodyCell): of the known planes of its pieces those with the most pieces behind them, moved out as far as anything of these can be touched, that a car in the cell can be before.
    void Floors(const std::vector<std::uint32_t> &list, V low, V high, V (&floor)[2], double (&offset)[2], std::vector<std::uint32_t> (&part)[4]) const {
        const auto top = [&](std::uint32_t i, V n) { const Placed &t = pieces[i]; double most = -1.0e30; for (int half = 0; half < (t.two ? 2 : 1); ++half) for (const V &c : t.reached[half]) most = std::fmax(most, Dot(n, c)); return most + t.box[1] + slack; };
        const V middle = Times(Plus(low, high), 0.5), half = Minus(high, middle); std::vector<unsigned char> behind(list.size(), 0);
        for (int k = 0; k < 2; ++k) {
            V best{0, 0, 0}; double at = 1.0, most = 0.0; std::vector<V> tried;
            for (const std::uint32_t c : list) {
                const Placed &t = pieces[c]; if (!t.known || t.box[1] > 0.1) continue;
                const double wide = std::fabs(t.normal.x) * half.x + std::fabs(t.normal.y) * half.y + std::fabs(t.normal.z) * half.z, before = Dot(t.normal, middle) + wide - t.offset - FloorLeast; if (before <= 0.0) continue;
                int again = 0; for (const V &v : tried) again += Dot(v, t.normal) > 0.999999 ? 1 : 0; if (again > 3) continue; tried.push_back(t.normal); if (tried.size() > 64u) break;
                const double limit = t.offset + FloorSlack; double n = 0.0, far = -1.0e30;
                for (std::size_t i = 0; i < list.size(); ++i) { const double h = top(list[i], t.normal); if (h <= limit) { n += behind[i] != 0 ? 0.3 : 1.0; far = std::fmax(far, h); } }
                if (n == 0.0) continue;
                // (how much of the cell is so far before it that a car's middle can be there: FloorLeast)
                const double portion = std::fmin(1.0, (Dot(t.normal, middle) + wide - far - FloorLeast) / (2.0 * wide)), worth = portion * n;
                if (worth > most) { most = worth; best = t.normal; at = far; }
            }
            floor[k] = best; offset[k] = at;
            if (most > 0.0) for (std::size_t i = 0; i < list.size(); ++i) if (top(list[i], best) <= at) behind[i] |= 1 << k;
        }
        for (auto &p : part) p.clear();
        for (std::size_t i = 0; i < list.size(); ++i) part[behind[i] == 1 ? 0 : behind[i] == 0 ? 1 : behind[i] == 2 ? 2 : 3].push_back(list[i]);
    }
#ifndef FLOOR_SLACK
#define FLOOR_SLACK 0.05
#endif
    static constexpr double FloorSlack = FLOOR_SLACK, FloorLeast = 0.25;
    // One block; its words are written before 'bricks' names it.
    void Fill(std::uint32_t at, const std::vector<std::uint32_t> &its) {
        const std::uint32_t X = at % table.size[0], Y = at / table.size[0] % table.size[1], Z = at / table.size[0] / table.size[1];
        if (bricks[at] > 1u || X == 0u || Y == 0u || Z == 0u || X + 1u >= table.size[0] || Y + 1u >= table.size[1] || Z + 1u >= table.size[2]) return;
        const V from = {table.origin[0] + double(BlockSize) * X, table.origin[1] + double(BlockSize) * Y, table.origin[2] + double(BlockSize) * Z}; const std::uint32_t number = static_cast<std::uint32_t>(ofBlock.size());
        const auto grown = [&](V low, double size, V &l, V &h) { l = Minus(low, {slack, slack, slack}); h = Plus(low, {size + slack, size + slack, size + slack}); };
        std::vector<std::uint32_t> wheel(WheelCells, 0u), list, near, part[4]; std::vector<BodyCell> bodies(BodyCells, BodyCell{{{0, 0, 0, 1}, {0, 0, 0, 1}}, 0u, 0u, {}}); std::map<std::vector<std::uint32_t>, BodyCell> ofThis;
        const std::uint32_t big = 1u << BodyBits, small = 1u << (WheelBits - BodyBits);
        const double step = double(BlockSize) / big, fine = step / small;
        for (std::uint32_t z = 0u; z < big; ++z) for (std::uint32_t y = 0u; y < big; ++y) for (std::uint32_t x = 0u; x < big; ++x) {
            const V corner = Plus(from, {x * step, y * step, z * step}); V l, h; grown(corner, step, l, h);
            list.clear(); near.clear(); const auto reaches = [&](std::uint32_t i, double reach, double aside) { for (int half = 0; half < (pieces[i].two ? 2 : 1); ++half) if (NearTo(pieces[i], half, l, h, reach, aside, aside > 0.0 ? 1 : 0)) return true; return false; };
            for (const std::uint32_t i : its) { if (reaches(i, bodyAll, bodyAside)) list.push_back(i); if (reaches(i, wheelReach, 0.0)) near.push_back(i); }
            BodyCell &cell = bodies[x + big * (y + big * z)];
            if (list.size() > MostBodyPieces) cell.all = TooMany << 24u;
            else if (!list.empty()) {
                V floor[2]; double offset[2]; Floors(list, l, h, floor, offset, part);
                std::vector<std::uint32_t> key; for (const auto &p : part) { key.insert(key.end(), p.begin(), p.end()); key.push_back(~0u); }
                BodyCell made{}; std::uint32_t eights = 0u;
                for (int k = 0; k < 2; ++k) { const float v[4] = {float(floor[k].x), float(floor[k].y), float(floor[k].z), float(offset[k])}; std::memcpy(made.floor[k], v, 16); for (int i = 0; i < 4; ++i) { std::uint32_t w; std::memcpy(&w, v + i, 4); key.push_back(w); } }
                for (int k = 0; k < 4; ++k) { const std::uint32_t n = static_cast<std::uint32_t>(part[k].size() + 7u) / 8u; if (k < 3) made.parts |= n << 8 * k; eights += n; }
                auto found = ofThis.find(key);
                if (found == ofThis.end()) {
                    const std::uint32_t first = static_cast<std::uint32_t>(bodyLists.size() / 8u); made.all = eights << 24u | first;
                    if (first >= 1u << 21u || eights >= TooMany) made = {{{0, 0, 0, 1}, {0, 0, 0, 1}}, TooMany << 24u, 0u, {}};
                    found = ofThis.emplace(key, made).first;
                    const auto side = [](double low, bool up) { const double steps = up ? std::ceil(low * StepsAMeter) + 1.0 : std::floor(low * StepsAMeter) - 1.0; return static_cast<std::uint32_t>(std::fmin(std::fmax(steps, 0.0), 511.0)); };
                    for (const auto &these : part) { for (const std::uint32_t i : these) {
                        const Placed &t = pieces[i]; const double room = t.box[1] + slack, x = from.x - BoxAside, y = from.y - BoxAside, z = from.z - BoxAside; bodyLists.push_back(i);
                        boxes.push_back({side(t.low.x - room - x, false) | side(t.low.y - room - y, false) << 10u | side(t.low.z - room - z, false) << 20u, side(t.high.x + room - x, true) | side(t.high.y + room - y, true) << 10u | side(t.high.z + room - z, true) << 20u | BoxHigh});
                    }
                    while (bodyLists.size() % 8u != 0u) { bodyLists.push_back(nobody); boxes.push_back(boxes[0]); } }
                }
                cell = found->second;
            }
            if (near.empty()) continue;
            for (std::uint32_t c = 0u; c < small * small * small; ++c) {
                const std::uint32_t i = c % small, j = c / small % small, k = c / small / small; grown(Plus(corner, {i * fine, j * fine, k * fine}), fine, l, h);
                list.clear(); for (const std::uint32_t n : near) if (reaches(n, wheelReach, 0.0)) list.push_back(n);
                std::uint32_t &word = wheel[CellOf(x * small + i, y * small + j, z * small + k)];
                if (list.empty()) continue;
                if (list.size() > MostWheelNames) { word = TooMany << 24u; continue; }
                if (list.size() == 1u) { word = 1u << 24u | list[0]; continue; }
                auto found = wheelLists.find(list);
                if (found == wheelLists.end()) { found = wheelLists.emplace(list, static_cast<std::uint32_t>(lists.size() / 4u)).first; lists.insert(lists.end(), list.begin(), list.end()); while (lists.size() % 4u != 0u) lists.push_back(nobody); }
                word = found->second < 1u << 24u ? static_cast<std::uint32_t>(list.size()) << 24u | found->second : TooMany << 24u;
            }
        }
        wheelCells.insert(wheelCells.end(), wheel.begin(), wheel.end()); bodyCells.insert(bodyCells.end(), bodies.begin(), bodies.end()); ofBlock.push_back(at); bricks[at] = number;
    }
    std::uint32_t nobody = 0u;   // (what fills a list's last four: a piece that nothing meets)
    void AddNobody() { nobody = static_cast<std::uint32_t>(flat.size()); named.push_back({NoSurface, 0u}); named.push_back({NoSurface, 0u}); flat.push_back({{0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}, 0u, {0.0f, 0.0f, 0.0f, 0.0f}}); }
    void AddBody(const Placed &t) {
        const V m = Times(Plus(t.low, t.high), 0.5); const V h = Times(Minus(t.high, t.low), 0.5); const auto side = [&](double size) { const double steps = std::ceil((size + t.edge + slack) * HalfSteps); return steps < 511.0 ? static_cast<std::uint32_t>(steps) : 511u; };
        const double first = std::fmax(t.room[0], t.room[1] / 3.2) + added; std::uint32_t plane = 0u; if (t.known) while (plane < 3u && (1.0 + 0.75 * plane) * first < t.room[1] + added) ++plane;
        named.push_back({t.surface, t.cell[0]}); named.push_back({t.surface, t.two ? t.cell[1] : t.cell[0]});
        const double k = 0.9 * BodyRoom / (t.known ? first : 1.0);   // (a plane that is less sure is made shorter, one that is surer longer: the same test then leaves it more room, or less)
        // (the line: of two triangles from corner 0 to corner 2, of one alone its longest side; the first triangle is on the side that m points away from)
        int from = 0, to = 2, other = 1; if (!t.two) for (int i = 0; i < 3; ++i) if (Length(Minus(t.corner[(i + 1) % 3], t.corner[i])) > Length(Minus(t.corner[to], t.corner[from]))) { from = i; to = (i + 1) % 3; other = (i + 2) % 3; }
        V m2 = Cross(t.known ? t.normal : V{0, 0, 0}, Minus(t.corner[to], t.corner[from])); const double size = Length(m2); m2 = size > 1.0e-6 ? Times(m2, 1.0 / size) : V{0, 0, 0}; if (Dot(m2, Minus(t.corner[other], t.corner[from])) > 0.0) m2 = Times(m2, -1.0);
        double past = 0.0; for (int half = 0; half < (t.two ? 2 : 1); ++half) for (const V &c : t.reached[half]) past = std::fmax(past, Dot(m2, Minus(c, t.corner[from])) * (half == 0 ? 1.0 : -1.0));   // (how far they are on the other's side)
        m2 = Times(m2, std::fmin(1.0, 0.9 * BodyRoom / (t.edge + slack + past)));
        flat.push_back({{float(k * t.normal.x), float(k * t.normal.y), float(k * t.normal.z), float(k * t.offset)}, {float(m.x), float(m.y), float(m.z)}, side(h.x) | side(h.y) << 9u | side(h.z) << 18u | (t.turn > TurnLeast * 16.0 ? 2u : t.turn > TurnLeast ? 1u : 0u) << 27u | (t.two ? 1u : 0u) << 29u | plane << 30u, {float(m2.x), float(m2.y), float(m2.z), float(Dot(m2, t.corner[from]))}});
    }
    // All blocks that are asked for. How many were made.
    std::uint32_t FillWanted(std::uint32_t *asked) {
        if (!good) return 0u;
        std::map<std::uint32_t, std::vector<std::uint32_t>> wanted; for (std::uint32_t i = 0; i < std::min(asked[0], WantedMost); ++i) if (bricks[asked[1u + i]] <= 1u) wanted[asked[1u + i]];
        asked[0] = 0u;
        if (wanted.empty()) return 0u;
        for (std::size_t p = 0; p < pieces.size(); ++p) {
            const Placed &t = pieces[p]; const double r = std::fmax(bodyAll, wheelReach) + t.box[1] + slack; const double lows[3] = {t.low.x - r, t.low.y - r, t.low.z - r}, highs[3] = {t.high.x + r, t.high.y + r, t.high.z + r}; long a[3], b[3];
            for (int k = 0; k < 3; ++k) { a[k] = std::max(0L, long(std::floor((lows[k] - table.origin[k]) / BlockSize))); b[k] = std::min(long(table.size[k]) - 1L, long(std::floor((highs[k] - table.origin[k]) / BlockSize))); }
            if (double(b[0] - a[0] + 1) * double(b[1] - a[1] + 1) * double(b[2] - a[2] + 1) > 2.0 * wanted.size() + 1000.0) { for (auto &w : wanted) { const long x = w.first % table.size[0], y = w.first / table.size[0] % table.size[1], z = w.first / table.size[0] / table.size[1]; if (x >= a[0] && x <= b[0] && y >= a[1] && y <= b[1] && z >= a[2] && z <= b[2]) w.second.push_back(static_cast<std::uint32_t>(p)); } continue; }
            for (long z = a[2]; z <= b[2]; ++z) for (long y = a[1]; y <= b[1]; ++y) for (long x = a[0]; x <= b[0]; ++x) { const auto w = wanted.find(static_cast<std::uint32_t>(x + table.size[0] * (y + table.size[1] * z))); if (w != wanted.end()) w->second.push_back(static_cast<std::uint32_t>(p)); }
        }
        const std::size_t before = ofBlock.size(); for (const auto &w : wanted) Fill(w.first, w.second); return static_cast<std::uint32_t>(ofBlock.size() - before);
    }
};
}  // namespace nearlist
