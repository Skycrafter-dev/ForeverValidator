// Generated from src/simulation/backends/cuda/core/near_table.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The contacts of a warp's cars from the map table (near_scene.h, MapTable): a car asks the cells of its wheels' centers and of its middle, a sieve picks the triangles, and the exact collision is the lists' one (near.cuh).
// For the kernel that has this way alone (hip_search_core_table.cu): code that is there for the lists makes it slower even where it never runs.
#pragma once
#include "simulation/backends/hip/generated/core/near.cuh"
#include "simulation/backends/hip/generated/core/near_exact.cuh"
#include "simulation/backends/hip/generated/core/map_sieve.cuh"
namespace nearlist {
__device__ __forceinline__ Named ReadNamed(const Named *from) {
#if defined(FOREVERVALIDATOR_HIP_CODE_ON_PROCESSOR)
    return *from;
#else
    const uint2 v = *reinterpret_cast<const uint2 *>(from);
    return {v.x, v.y};
#endif
}
#if defined(FOREVERVALIDATOR_HIP_CODE_ON_PROCESSOR)
#define NEAR_TABLE(i, n) gTab[i] += (n)
inline long gTab[8]; inline long gFloor[5]; inline long byTable = 0, byLists = 0;
#else
#define NEAR_TABLE(i, n) ((void)0)
#endif
struct TableSearch : Search {
    std::uint32_t clean = 0u;   // (the cars whose matrix near_exact.cuh knows its way with)
    // No zero in it, nor a number so small that a product with it could become one.
    __device__ __forceinline__ static bool Clean(const GmMat3 &r) {
        const auto least = [](const GmVec3 &v) { return fminf(fminf(fabsf(v.x), fabsf(v.y)), fabsf(v.z)); };
        return fminf(fminf(least(r.basisX), least(r.basisY)), least(r.basisZ)) > 1.0e-20f;
    }
    // A contact of the lanes in 'who' put down.
    template <bool Kinds> __device__ __forceinline__ void Say(const Touch &touch, std::uint32_t whose, std::uint32_t who) {
            const std::uint32_t at = touches + __popc(who & before);
            const std::uint32_t slot = atomicAdd(&b.place[whose].touches, 1u) & 0xffffu;
            if (at < MostContacts && slot < ContactsOfCar) {
                uint4 w[4];
                __builtin_memcpy(w, &touch, sizeof w);
                uint4 *const to = reinterpret_cast<uint4 *>(back->touch + at);
#pragma unroll
                for (std::uint32_t k = 0u; k < 4u; ++k) to[k] = w[k];
                back->tag[slot][whose] = {touch.point.x, at << 4u | (touch.what >> 9u & 7u) << 1u | (touch.what >> 8u & 1u)};
            } else if (at >= MostContacts) {   // (as Search::Exact does)
                atomicOr(&b.place[whose].touches, 0x8000u);
            }
    }
    // The exact test of the map table's triangles: as near_exact.cuh does it, whose general way goes a surface that does not stand straight and a car whose matrix has a zero.
    __device__ __forceinline__ void ExactOfTable(std::uint32_t from, std::uint32_t count, std::uint32_t it, const MapFace &f) {
        const std::uint32_t whose = it >> 27u, h = it >> 24u & 7u;
        const bool general = (f.what >> 3u & car.plain >> h & clean >> whose & 1u) == 0u;
        const std::uint32_t s = car.hot.shape[h];
        const Shape &shape = car.shape[s];
        const float4 *const p = b.pose[whose];
        const float4 r0 = p[0], r1 = p[1], r2 = p[2];
        const GmMat3 r = {{r0.x, r0.y, r0.z}, {r1.x, r1.y, r1.z}, {r2.x, r2.y, r2.z}};
        const GmVec3 center = cd::TransformPoint({r, {b.place[whose].x, b.place[whose].y, b.place[whose].z}}, {shape.center[0], h < 4u ? reinterpret_cast<const float *>(p + 3)[h] : shape.center[1], shape.center[2]});
        const auto vec = [](const float (&v)[3]) { return GmVec3{v[0], v[1], v[2]}; };
        const auto least = [](float a, float b, float c) { return fminf(a, fminf(b, c)); };
        const auto most = [](float a, float b, float c) { return fmaxf(a, fmaxf(b, c)); };
        const GmVec3 c0 = vec(f.corner0), c1 = vec(f.corner1), c2 = vec(f.corner2), low = {least(c0.x, c1.x, c2.x), least(c0.y, c1.y, c2.y), least(c0.z, c1.z, c2.z)}, high = {most(c0.x, c1.x, c2.x), most(c0.y, c1.y, c2.y), most(c0.z, c1.z, c2.z)};
        const LeanFace its = LeanFace{vec(f.at), f.what, vec(f.center), vec(f.half), {c0, c1, c2}, cd::Scale(cd::Add(low, high), 0.5f), cd::Scale(cd::Subtract(high, low), 0.5f)};
        const LeanFound found = LeanContact(LeanTurn(r, shape, h >= 4u), center, shape, 0u, its, general, [&] { return WaysOf(ShapeWorld<false>(whose, shape, s), shape, cd::ReadScene(parts.places + f.surface), its, cd::ReadScene(parts.leaves + f.cell).bounds); });
        bool is = (from + lane < count) & found.found, primary = found.primary;
        Touch touch;
        if constexpr (AnyCar) {   // (a sphere: all of its contact as Search::Exact makes it)
            const bool sphere = (any->spheres >> s & 1u) != 0u;
            is = is & !sphere;
            if (sphere && from + lane < count) {
                const GmVec3 radii = {shape.radius[0], shape.radius[1], shape.radius[2]};
                const GmIso4 shapeWorld = ShapeWorld<false>(whose, shape, s);
                const HipSceneSurfacePlace place = cd::ReadScene(parts.places + f.surface);
                const HipSceneMeshLeaf leaf = cd::ReadScene(parts.leaves + f.cell);
                if (cd::BoundsIntersect(cd::TransformBox({{0.0f, 0.0f, 0.0f}, radii}, shapeWorld), place.worldBounds)) {
                    const cd::ShapeOnMesh placed = cd::PlaceShapeOnMesh<true>(place.worldToLocal, radii, {}, shapeWorld);
                    cd::SphereContact ball;
                    GmVec3 normal = cd::ReadScene(cd::SceneSection<HipSceneMeshLeafNormal>(packed, packed->meshLeafNormals) + f.cell).normal;
                    if (cd::BoundsIntersect(placed.box, leaf.bounds) && cd::CollideLeaf<true>(placed, radii.y, leaf.vertices, normal, ball)) {
                        touch.normal = cd::TransformDirection(place.localToWorld.rotation, ball.normal);
                        touch.separation = cd::TransformDirection(place.localToWorld.rotation, ball.separation);
                        touch.point = cd::TransformPoint(place.localToWorld, ball.point);
                        touch.face = normal;
                        primary = ball.primary;
                        is = true;
                    }
                }
            } else {
                touch.normal = found.normal; touch.separation = found.separation; touch.point = found.point; touch.face = found.face;
            }
        } else {
            touch.normal = found.normal; touch.separation = found.separation; touch.point = found.point; touch.face = found.face;
        }
        const std::uint32_t who = HipCoreBallot(0xffffffffu, is);
        if (is) {
            touch.what = (f.what >> 8u & 255u) | (primary ? 1u << 8u : 0u) | s << 9u | (f.what >> 16u & 1u) << 12u;
            touch.surface = f.surface; touch.actor = f.actor; touch.record = f.record;
            Say<false>(touch, whose, who);
        }
        touches += __popc(who);
        if (lane == 0u) NEAR_TABLE(7, __popc(who));
        if (touches > MostContacts) room = false;
    }

    // (what the exact test alone asks of a car)
    __device__ __forceinline__ void PublishPlace(const GmIso4 &pose, const float (&wheelY)[4]) {
        const GmMat3 &r = pose.rotation;
        b.pose[lane][0] = make_float4(r.basisX.x, r.basisX.y, r.basisX.z, 0.0f);
        b.pose[lane][1] = make_float4(r.basisY.x, r.basisY.y, r.basisY.z, 0.0f);
        b.pose[lane][2] = make_float4(r.basisZ.x, r.basisZ.y, r.basisZ.z, 0.0f);
        b.pose[lane][3] = make_float4(wheelY[0], wheelY[1], wheelY[2], wheelY[3]);
        b.place[lane].x = pose.translation.x; b.place[lane].y = pose.translation.y; b.place[lane].z = pose.translation.z; b.place[lane].touches = 0u;
    }
    // The map table (maptable.md): the cells of the wheels' centers and of the car's middle. False: the table does not know them.
    static constexpr std::uint32_t MostPieceNumber = 0x3ffffffu;
    template <std::uint32_t Of> struct Bits { static constexpr std::uint32_t Count = Of; };
    static constexpr std::uint32_t MostWheels = 192u;
    struct Cells { std::uint32_t wheel[4], body; float from[3]; bool waits; };   // (from: where the boxes of the body's block are counted from; waits: a block is not there yet)
    __device__ __forceinline__ bool LookUp(const MapTable &m, const GmIso4 &pose, const float (&wheelY)[4], bool turn, Cells &cells) const {
        const GmMat3 &r = pose.rotation; const GmVec3 &t = pose.translation;
        std::uint32_t block[5], in[5], place[5]; float height = 0.0f;
#pragma unroll
        for (std::uint32_t h = 0u; h < 5u; ++h) {
            const float cx = h < 4u ? car.hot.x[h & 3u] : m.middle[0], cy = h < 4u ? wheelY[h & 3u] : m.middle[1], cz = h < 4u ? car.hot.z[h & 3u] : m.middle[2];
            const float per = static_cast<float>(1u << (h < 4u ? WheelBits : BodyBits)) / BlockSize;
            float its = 0.0f;
            const auto axis = [&](float x, float y, float z, float at, float origin, std::uint32_t size) {   // (what is outside falls into a block at the rim, which is empty or never filled; no number is 0, and at 0 of x and z nothing is known: MapFillPlan::Rims)
                const float g = (fmaf(cz, z, fmaf(cy, y, fmaf(cx, x, at))) - origin) * per; its = g;
                const std::uint32_t c = static_cast<std::uint32_t>(fmaxf(g, 0.0f)), most = (size << (h < 4u ? WheelBits : BodyBits)) - 1u;
                return c < most ? c : most;
            };
            const std::uint32_t x = axis(r.basisX.x, r.basisY.x, r.basisZ.x, t.x, m.origin[0], m.size[0]), y = axis(r.basisX.y, r.basisY.y, r.basisZ.y, t.y, m.origin[1], m.size[1]); if (h == 4u) height = its; const std::uint32_t z = axis(r.basisX.z, r.basisY.z, r.basisZ.z, t.z, m.origin[2], m.size[2]);
            const std::uint32_t bits = h < 4u ? WheelBits : BodyBits, low = (1u << bits) - 1u;
            place[h] = (x >> bits) + m.size[0] * ((y >> bits) + m.size[1] * (z >> bits));
            in[h] = h < 4u ? CellOf(x & low, y & low, z & low) : (x & low) | (y & low) << bits | (z & low) << 2u * bits;
            if (h == 4u) { cells.from[0] = static_cast<float>(x >> bits) * BlockSize + (m.origin[0] - BoxAside); cells.from[1] = static_cast<float>(y >> bits) * BlockSize + (m.origin[1] - BoxAside); cells.from[2] = static_cast<float>(z >> bits) * BlockSize + (m.origin[2] - BoxAside); }
            block[h] = m.bricks[place[h]];
        }
        std::uint32_t most = 0u, missing = 0u;
#pragma unroll
        for (std::uint32_t h = 0u; h < 5u; ++h) {
            std::uint32_t word;
            if (h < 4u) word = m.wheelCells[block[h] * WheelCells + in[h]];
            else {
                // (the body before one of the cell's planes: what is behind that is left out)
                const BodyCell its = cd::ReadScene(m.bodyCells + block[h] * BodyCells + in[h]); const Hot &hot = car.hot; std::uint32_t after[2];
#pragma unroll
                for (std::uint32_t f = 0u; f < 2u; ++f) {
                    const float (&p)[4] = its.floor[f];
                    const float nx = Dot3(p[0], p[1], p[2], r.basisX.x, r.basisX.y, r.basisX.z), ny = Dot3(p[0], p[1], p[2], r.basisY.x, r.basisY.y, r.basisY.z), nz = Dot3(p[0], p[1], p[2], r.basisZ.x, r.basisZ.y, r.basisZ.z), before = Dot3(p[0], p[1], p[2], t.x, t.y, t.z) - (p[3] + BodyRoom);
                    const float xx = nx * nx, yy = ny * ny, zz = nz * nz, yz = ny * nz; std::uint32_t off = 0u;
#pragma unroll
                    for (std::uint32_t k = 0u; k < 4u; ++k) { const float (&s)[4] = hot.support[k]; const float beyond = fmaf(nz, hot.z[4u + k], fmaf(ny, hot.y[4u + k], fmaf(nx, hot.x[4u + k], before))); off |= __float_as_uint(beyond) | __float_as_uint(fmaf(beyond, beyond, -fmaf(yz, s[3], fmaf(zz, s[2], fmaf(yy, s[1], xx * s[0]))))); }
                    after[f] = off >> 31u;
                }
                const std::uint32_t one = its.parts & 255u, none = its.parts >> 8u & 255u, two = its.parts >> 16u, all = its.all >> 24u, skip = after[0] != 0u ? 0u : one, length = after[0] != 0u ? (after[1] != 0u ? all : one + none) : after[1] != 0u ? none + two : none;
                word = length << 24u | ((its.all & 0xffffffu) + skip);
#if defined(FOREVERVALIDATOR_HIP_CODE_ON_PROCESSOR)
                if (turn && word < TooMany << 24u) { gFloor[0] += its.all >> 24u; gFloor[1] += its.parts >> 8u & 255u; gFloor[2] += word >> 24u; gFloor[3] += after[0] & after[1]; ++gFloor[4]; }
#endif
            }
            if (h < 4u) cells.wheel[h & 3u] = word; else cells.body = word;
            most = word > most ? word : most; missing |= (block[h] <= 1u ? 1u : 0u) << h;
        }
        if (most >= Split << 24u) {   // (seldom: a cell of a crowded block that is split)
            most = cells.body;
            for (std::uint32_t h = 0u; h < 4u; ++h) {
                std::uint32_t word = cells.wheel[h];
                if (word >> 24u == Split) {
                    const float cx = car.hot.x[h], cy = wheelY[h], cz = car.hot.z[h];
                    const auto half = [&](float x, float y, float z, float at, float origin) { return static_cast<std::uint32_t>(fmaxf((fmaf(cz, z, fmaf(cy, y, fmaf(cx, x, at))) - origin) * (static_cast<float>(1u << WheelBits) / BlockSize), 0.0f) * 2.0f) & 1u; };
                    word = m.lists[4u * (word & 0xffffffu) + (half(r.basisX.x, r.basisY.x, r.basisZ.x, t.x, m.origin[0]) | half(r.basisX.y, r.basisY.y, r.basisZ.y, t.y, m.origin[1]) << 1u | half(r.basisX.z, r.basisY.z, r.basisZ.z, t.z, m.origin[2]) << 2u)];
                    cells.wheel[h] = word;
                }
                most = word > most ? word : most;
            }
        }
        cells.waits = turn && missing != 0u;
        if (cells.waits) for (std::uint32_t h = 0u; h < 5u; ++h) if ((missing >> h & 1u) != 0u) {   // (seldom)
            if (atomicCAS(m.bricks + place[h], 0u, 1u) == 0u) {
                const std::uint32_t slot = atomicAdd(m.wanted, 1u);
                if (slot < WantedMost) m.wanted[1u + slot] = place[h];
            }
        }
        const bool known = (most < TooMany << 24u) & (height == height) & ((cells.wheel[0] >> 24u) + (cells.wheel[1] >> 24u) + (cells.wheel[2] >> 24u) + (cells.wheel[3] >> 24u) <= MostWheels);   // (more of the wheels' pieces than there is room for at once: the other way)
#if defined(FOREVERVALIDATOR_HIP_CODE_ON_PROCESSOR)
        if (turn) ++(known ? byTable : byLists);
#if defined(TABLE_SAYS)
        if (turn && !known && !cells.waits) std::fprintf(stderr, "REFUSED at %.1f %.1f %.1f, blocks %u %u %u %u %u, names %u %u %u %u, eights %u, table from %.1f %.1f %.1f size %u %u %u\n", t.x, t.y, t.z, block[0], block[1], block[2], block[3], block[4], cells.wheel[0] >> 24u, cells.wheel[1] >> 24u, cells.wheel[2] >> 24u, cells.wheel[3] >> 24u, cells.body >> 24u, m.origin[0], m.origin[1], m.origin[2], m.size[0], m.size[1], m.size[2]);
#endif
#endif
        return known;
    }
    // The table's way. Its pools in shared memory, words of 32 bits, the car << 27 in each: the eights of the body's lists (which), the pieces whose boxes meet the body's, the pairs (the piece, the shape << 24),
    // and the triangles for the exact test (the place in 'named', the shape << 24).
    static constexpr std::uint32_t MostAsked = (sizeof(b.pair) + sizeof(b.hit)) / 4u, MostSifted = 224u, MostSure = 160u, MostPieces = 128u, MostEights = MostAsked - MostSifted - MostSure - MostPieces;
    __device__ __forceinline__ void RunTable(const MapTable &m, const GmIso4 &pose, bool turn, const Cells &cells) {
        std::uint32_t *const asked = reinterpret_cast<std::uint32_t *>(b.pair), *const sure = asked + MostSifted, *const pieces = sure + MostSure, *const eights = pieces + MostPieces;
        const Hot &hot = car.hot;
        clean = HipCoreBallot(0xffffffffu, turn && Clean(pose.rotation));
        // (the first names of the wheels' lists: they come while the body's box is made)
        const uint4 *const lists = reinterpret_cast<const uint4 *>(m.lists);
        uint4 names[4];
#pragma unroll
        for (std::uint32_t h = 0u; h < 4u; ++h) { names[h] = uint4{cells.wheel[h] & 0xffffffu, 0u, 0u, 0u}; if (turn && cells.wheel[h] >> 25u != 0u) names[h] = lists[cells.wheel[h] & 0xffffffu]; }
        // The box around the body in the world, in the steps of its cell's boxes.
        {
            const GmMat3 &r = pose.rotation; const GmVec3 &t = pose.translation;
            const auto axis = [&](float x, float y, float z, float at, float from, std::uint32_t shift, std::uint32_t &least, std::uint32_t &most) {
                const float xx = x * x, yy = y * y, zz = z * z, yz = y * z; float low = 1.0e9f, high = -1.0e9f;
#pragma unroll
                for (std::uint32_t k = 0u; k < 4u; ++k) {
                    const float (&s)[4] = hot.support[k];
                    const float middle = fmaf(z, hot.z[4u + k], fmaf(y, hot.y[4u + k], x * hot.x[4u + k])), square = fmaf(yz, s[3], fmaf(zz, s[2], fmaf(yy, s[1], xx * s[0]))), wide = square * NearRoot(square);
                    low = fminf(low, middle - wide); high = fmaxf(high, middle + wide);
                }
                const auto step = [&](float place) { return static_cast<std::uint32_t>(fminf(fmaxf(place, 0.0f), 511.0f)); };
                least |= step((at - from + low - 0.005f) * StepsAMeter) << shift; most |= step((at - from + high + 0.005f) * StepsAMeter + 1.0f) << shift;
            };
            std::uint32_t least = 0u, most = BoxHigh;
            axis(r.basisX.x, r.basisY.x, r.basisZ.x, t.x, cells.from[0], 0u, least, most); axis(r.basisX.y, r.basisY.y, r.basisZ.y, t.y, cells.from[1], 10u, least, most); axis(r.basisX.z, r.basisY.z, r.basisZ.z, t.z, cells.from[2], 20u, least, most);
            b.pose[lane][0].w = __uint_as_float(least); b.pose[lane][1].w = __uint_as_float(most);
        }
        // What a thread still has to put into the pools.
        std::uint32_t body = turn ? cells.body & 0xffffffu : 0u, bodyLeft = turn ? cells.body >> 24u : 0u, waits = turn ? (cells.wheel[0] >> 24u) + (cells.wheel[1] >> 24u) + (cells.wheel[2] >> 24u) + (cells.wheel[3] >> 24u) : 0u;
        // Room for as much of it as there is: how many of this thread's, from where on.
        const auto share = [&](std::uint32_t mine, std::uint32_t &all, std::uint32_t most, std::uint32_t &slot) {
            mine = mine < 255u ? mine : 255u;
            slot = Places<8u>(mine, all);
            if (all > most) all = most;
            const std::uint32_t left = slot < most ? most - slot : 0u;
            return mine < left ? mine : left;
        };
        struct Eight { uint4 two[4], names[2]; };
        struct Plane { float4 plane, rest; };
        std::uint32_t *const kidsAt = back->stack[0]; std::uint32_t kids = 0u;   // (eights that the tree of a crowded block has below those of the pool)
        std::uint32_t eight = 0u, allEights = 0u, piece = 0u, allPieces = 0u, sift = 0u, allSifted = 0u, tests = 0u, doneEights = 0u, donePieces = 0u, doneSifted = 0u;
        bool more4 = true;
        const std::uint32_t me = 1u << lane;
        // Words for a pool, in the threads' order. False: there is no room for all; those from the front that fit are in it, and 'done' says whose, till the round has come again.
        const auto put = [&](auto bits, std::uint32_t its, std::uint32_t &pooled, std::uint32_t most, std::uint32_t &done, const auto &write) {
            std::uint32_t with = pooled, to = Places<decltype(bits)::Count>(its, with);
            if (with <= most) { write(to); pooled = with; done = 0u; return true; }
            const bool fits = to + its <= most;
            if (fits) write(to);
            const std::uint32_t front = HipCoreBallot(0xffffffffu, fits), end = HipCoreShuffle(0xffffffffu, to + its, front == 0u ? 0u : __popc(front) - 1);
            if (front != 0u) pooled = end;
            done |= front;
            return false;
        };
        for (;;) {   // (nearly always twice: the wheels, then the body; what is less than a round of the wheels' pairs waits for the body's)
            if (sift + 32u > allSifted) {
                const std::uint32_t rest = allSifted - sift;
                if (rest != 0u && sift != 0u) { const std::uint32_t its = asked[sift + lane]; SyncWarp(); if (lane < rest) asked[lane] = its; }
                sift = 0u; allSifted = rest;
                if (more4) {   // the wheels: every piece that their cells name, of as many cars as there is room for
                    std::uint32_t all = rest, slot = Places<8u>(waits, all);
                    const bool fits = slot + waits <= MostSifted;
                    if (all > MostSifted) { const std::uint32_t front = HipCoreBallot(0xffffffffu, fits); all = HipCoreShuffle(0xffffffffu, slot + waits, __popc(front) - 1); }   // (the first of them always fits: MostWheels)
                    allSifted = all;
                    if (fits && waits != 0u) {
                        std::uint32_t *to = asked + slot;
#pragma unroll
                        for (std::uint32_t h = 0u; h < 4u; ++h) {
                            const std::uint32_t count = cells.wheel[h] >> 24u, whose = lane << 27u | h << 24u; uint4 its = names[h];
#pragma unroll 1
                            for (std::uint32_t k = 0u; k < count;) {
                                to[0] = its.x | whose;
                                if (k + 1u < count) to[1] = its.y | whose;
                                if (k + 2u < count) to[2] = its.z | whose;
                                if (k + 3u < count) to[3] = its.w | whose;
                                const std::uint32_t n = count - k < 4u ? count - k : 4u; to += n; k += n;
                                if (k < count) its = lists[(cells.wheel[h] & 0xffffffu) + (k >> 2u)];
                            }
                        }
                        waits = 0u;
                    }
                    more4 = HipCoreAny(0xffffffffu, waits != 0u);
                } else {
                if (piece >= allPieces) {
                    piece = allPieces = 0u;
                    if (eight >= allEights) {
                        std::uint32_t slot;
                        eight = allEights = 0u;
                        if (kids != 0u) {   // (the last ones first, and no more than what is below them has room for)
                            const std::uint32_t left = (2u * StackItems - kids) / 8u, fits = left < MostEights ? left : MostEights;
                            allEights = kids < fits ? kids : fits; kids -= allEights;
                            for (std::uint32_t k = lane; k < allEights; k += 32u) eights[k] = kidsAt[kids + k];
                            if (allEights == 0u) { room = false; kids = 0u; }
                        } else {
                        const std::uint32_t mine = share(bodyLeft, allEights, MostEights, slot);
                        for (std::uint32_t k = 0u; k < mine; ++k) eights[slot + k] = body + k | lane << 27u;
                        body += mine; bodyLeft -= mine;
                        }
                        SyncWarp();
                    }
                    // 1. The body: eight pieces of its cell's list, whichever car's: whose boxes meet the body's.
                    eight = Rounds(eight, allEights, [&](std::uint32_t i) { return eights[i]; }, [&](std::uint32_t it) { const uint4 *const boxes = reinterpret_cast<const uint4 *>(m.boxes) + 4u * (it & 0xffffffu), *const its = reinterpret_cast<const uint4 *>(m.bodyLists) + 2u * (it & 0xffffffu);
                            return Eight{{boxes[0], boxes[1], boxes[2], boxes[3]}, {its[0], its[1]}}; },
                        [&](std::uint32_t from, std::uint32_t it, const Eight &boxes) {
                            const std::uint32_t whose = it >> 27u, least = __float_as_uint(b.pose[whose][0].w), most = __float_as_uint(b.pose[whose][1].w);
                            std::uint32_t found = 0u;
#pragma unroll
                            for (std::uint32_t i = 0u; i < 4u; ++i) {
                                const uint4 two = boxes.two[i];
                                found |= ((((two.y - least) & (most - two.x) & BoxHigh) == BoxHigh ? 1u : 0u) | (((two.w - least) & (most - two.z) & BoxHigh) == BoxHigh ? 2u : 0u)) << (2u * i);
                            }
                            if (from + lane >= allEights || (doneEights & me) != 0u) found = 0u;
                            NEAR_TABLE(0, from + lane < allEights && (doneEights & me) == 0u); if (lane == 0u) NEAR_TABLE(4, 1);
                            return put(Bits<4u>{}, __popc(found), allPieces, MostPieces, doneEights, [&](std::uint32_t to) {
#pragma unroll
                                for (std::uint32_t i = 0u; i < 2u; ++i) {
                                    const uint4 n = boxes.names[i]; const std::uint32_t car = whose << 27u;
                                    if ((found >> 4u * i & 1u) != 0u) pieces[to++] = n.x | car;
                                    if ((found >> 4u * i & 2u) != 0u) pieces[to++] = n.y | car;
                                    if ((found >> 4u * i & 4u) != 0u) pieces[to++] = n.z | car;
                                    if ((found >> 4u * i & 8u) != 0u) pieces[to++] = n.w | car;
                                }
                            });
                        });
                    SyncWarp();
                }
                // 1b. Such a piece: which of the body's shapes reach its plane.
                piece = Rounds(piece, allPieces, [&](std::uint32_t i) { return pieces[i]; }, [&](std::uint32_t it) { const float4 *const of = reinterpret_cast<const float4 *>(m.pieces + ((it & KidBit) != 0u ? 0u : it & 0xffffffu)); return Plane{of[0], of[1]}; },
                    [&](std::uint32_t from, std::uint32_t it, const Plane &its) {
                        const float4 &p = its.plane;
                        std::uint32_t found = 0u;
                        const bool mine = from + lane < allPieces && (donePieces & me) == 0u; const std::uint32_t deeper = HipCoreBallot(0xffffffffu, mine && (it & KidBit) != 0u);
                        if (deeper != 0u) {   // (no piece: an eight)
                            if ((deeper & me) != 0u) kidsAt[kids + __popc(deeper & before)] = it & ~KidBit;
                            kids += __popc(deeper); donePieces |= deeper;
                        }
                        if (mine && (deeper & me) == 0u) {
                            const std::uint32_t whose = it >> 27u;
                            const float4 *const p4 = b.pose[whose];
                            const float4 r0 = p4[0], r1 = p4[1], r2 = p4[2]; const auto &t = b.place[whose];
                            const float nx = Dot3(p.x, p.y, p.z, r0.x, r0.y, r0.z), ny = Dot3(p.x, p.y, p.z, r1.x, r1.y, r1.z), nz = Dot3(p.x, p.y, p.z, r2.x, r2.y, r2.z), before = Dot3(p.x, p.y, p.z, t.x, t.y, t.z) - p.w;
                            const float xx = nx * nx, yy = ny * ny, zz = nz * nz, yz = ny * nz, room = PlaneRoomOf(__float_as_uint(its.rest.w));
#pragma unroll
                            for (std::uint32_t k = 0u; k < 4u; ++k) {
                                const float (&s)[4] = hot.support[k];
                                const float off = fmaf(nz, hot.z[4u + k], fmaf(ny, hot.y[4u + k], fmaf(nx, hot.x[4u + k], before))), beyond = fmaxf(off - room, 0.0f), reach = fmaf(yz, s[3], fmaf(zz, s[2], fmaf(yy, s[1], xx * s[0])));
                                const std::uint32_t out = __float_as_uint(off + room) | __float_as_uint(fmaf(-beyond, beyond, reach));   // (the signs: the center behind the plane, or farther before it than the shape reaches)
                                found |= (~out >> 31u) << k;
                            }
                        }
                        NEAR_TABLE(1, from + lane < allPieces && (donePieces & me) == 0u);
                        return put(Bits<3u>{}, __popc(found), allSifted, MostSifted, donePieces, [&](std::uint32_t to) { for (; found != 0u; found &= found - 1u) asked[to++] = it | (4u + cd::LowestBit(found)) << 24u; });
                    });
                }
                SyncWarp();
            }
            const bool last = !more4 && piece >= allPieces && eight >= allEights && kids == 0u && !HipCoreAny(0xffffffffu, bodyLeft != 0u);
            const std::uint32_t now = last ? allSifted : allSifted & ~31u;
            // 2. A shape and a piece. Where the ellipsoid cuts the piece's plane there is an ellipse, and what they touch in is in it: it is in a ball around the ellipse's middle, which has to reach the piece's box and one of its triangles.
            sift = Rounds(sift, now, [&](std::uint32_t i) { return asked[i]; }, [&](std::uint32_t it) { return cd::ReadScene(m.pieces + (it & 0xffffffu)); },
                [&](std::uint32_t from, std::uint32_t it, const FlatPiece &p) {
                    std::uint32_t found = 0u;
                    if (from + lane < now && (doneSifted & me) == 0u) {
                        const std::uint32_t whose = it >> 27u, h = it >> 24u & 7u;
                        const float4 *const p4 = b.pose[whose]; const auto &t = b.place[whose];
                        found = Sieve(hot, p, h, p4[0], p4[1], p4[2], t.x, t.y, t.z, h < 4u ? reinterpret_cast<const float *>(p4 + 3)[h] : hot.y[h]);
                    }
                    if (lane == 0u) NEAR_TABLE(6, 1); NEAR_TABLE(5, from + lane < now && (doneSifted & me) == 0u);
                    return put(Bits<2u>{}, __popc(found), tests, MostSure, doneSifted, [&](std::uint32_t to) {
                        const std::uint32_t name = (it & 0x7fffffu) << 1u | (it & 0xff000000u);
                        if ((found & 1u) != 0u) sure[to++] = name;
                        if ((found & 2u) != 0u) sure[to] = name + 1u;
                    });
                });
            const bool full = sift < now, more = full || !last;
#if defined(FOREVERVALIDATOR_HIP_CODE_ON_PROCESSOR)
            if (lane == 0u && (full || !more)) { gTab[2] += tests; gTab[3] += (tests + 31) / 32; }
#endif
            if (full || !more) {
                SyncWarp();
                Rounds(0u, tests, [&](std::uint32_t k) { return sure[k]; }, 
[&](std::uint32_t it) { return cd::ReadScene(m.faces + (it & 0xffffffu)); },
                       [&](std::uint32_t from, std::uint32_t it, const MapFace &face) { NEAR_COUNT(3); ExactOfTable(from, tests, it, face); return true; });
                tests = 0u;
                SyncWarp();
            }
            if (!more) break;
        }
        SyncWarp();
    }

};
}  // namespace nearlist
