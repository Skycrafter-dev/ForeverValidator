// The sieve of the search core: which triangles may touch which shapes of the car. A warp's cars share their lists of near triangles, which are
// in shared memory; all 32 threads make them together. Needs every thread of the block (one warp) at the same place, finished cars too.
#pragma once
#include "simulation/backends/cuda/cuda_collision.cuh"
#include "simulation/backends/cuda/cuda_collision_response.cuh"
#include "simulation/backends/cuda/core/near_scene.h"
#include "simulation/backends/cuda/core/quick.cuh"
namespace nearlist {
namespace col = forevervalidator::simulation::cuda::collision;
namespace cx = forevervalidator::simulation::cuda::exact;
namespace cd = forevervalidator::simulation::cuda::collision::detail;
#ifndef NEAR_SITE
#define NEAR_SITE 4.0f  // cars so near each other (meters, each axis) share a list
#endif
#ifndef NEAR_AHEAD
#define NEAR_AHEAD 4.0f  // ticks that a list is meant to last
#endif
#ifndef NEAR_STACK
#define NEAR_STACK 1024
#endif
#ifdef CORE_TIMES
#define NEAR_CLOCK(n) times->Clock(n)
#define NEAR_COUNT(n) ++times->counts[n]
#else
#define NEAR_CLOCK(n)
#define NEAR_COUNT(n)
#endif
#ifdef NEAR_ROUNDS  // (the processor's stand-in counts rounds)
inline long long rounds[16];
#define NEAR_ROUND(n, v) (threadIdx.x == 0u ? void(rounds[n] += (v)) : void())
#else
#define NEAR_ROUND(n, v)
#endif
constexpr std::uint32_t MostRecords = 4096u, StackItems = NEAR_STACK, NoList = 0xffffffffu;
constexpr std::uint32_t MostHits = 768u, MostPairs = 448u;  // that are in the stages at once
constexpr std::uint32_t MostContacts = 4096u, ContactsOfCar = 128u, ContactsInShared = 16u;  // of a warp, of a car
// A row that the same launch has written: plain loads (cd::ReadScene's are for what stays the same during a launch).
template <typename T>
__device__ __forceinline__ T ReadBack(const T *from) {
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
    return *from;
#else
    uint4 words[sizeof(T) / 16u];
#pragma unroll
    for (std::uint32_t k = 0u; k < sizeof(T) / 16u; ++k) words[k] = reinterpret_cast<const uint4 *>(from)[k];
    T result;
    __builtin_memcpy(&result, words, sizeof(T));
    return result;
#endif
}

// A contact, in the world. what: the other side's material, 1 << 8 a face's own, the shape << 9, 1 << 12 a trigger's.
struct alignas(16) Touch { GmVec3 normal, point, separation, face; std::uint32_t what, surface, actor, record; };
static_assert(sizeof(Touch) == 64u);
// What the exact test wants of a surface besides its place.
struct alignas(16) Ground { std::uint32_t firstMaterial, materialCount, order, unused; };
// A triangle's box in steps of the region: least and most, 9 bits an axis; the bit above is set in most.
struct alignas(8) Box { std::uint32_t least, most; };
// A flat piece of a list, in global memory: the corners from the center of its region. One triangle, or two (near_scene.h, PairUp): the corners 0, 1, 2 and 0, 2, 3, in the way round of their meshes; of one alone the last corner is the first. (near_scene.h's Piece, placed)
// rooms: for the triangle's plane (a thin triangle's turns easily) and for its points, 16 bits each (Rooms). surface: above its 27 bits (SiteShift) how often the point's room is to be doubled for the triangle's box.
// second: the second one's cell; NoNode: there is none.
struct alignas(16) Record { GmVec3 corners[4]; std::uint32_t rooms, second, cell, surface; };
static_assert(sizeof(Record) == 64u && offsetof(Record, rooms) == 48u);
struct alignas(16) Place { std::uint32_t rooms, second, cell, surface; };
// A float's upper half, the next greater one.
__device__ __forceinline__ std::uint32_t Rooms(float plane, float point) { return ((__float_as_uint(plane) + 0xffffu) & 0xffff0000u) | (__float_as_uint(point) + 0xffffu) >> 16u; }
__device__ __forceinline__ float PlaneRoom(const Record &t) { return __uint_as_float(t.rooms & 0xffff0000u); }
__device__ __forceinline__ float PointRoom(const Record &t) { return __uint_as_float(t.rooms << 16u); }
__device__ __forceinline__ float BoxRoom(const Record &t) { return __uint_as_float((t.rooms << 16u) + (t.surface >> SiteShift << 23u)); }
__device__ __forceinline__ std::uint32_t Doublings(std::uint32_t rooms, float box) {
    const std::uint32_t point = rooms << 16u, whole = __float_as_uint(box);
    const std::uint32_t times = whole > point ? (whole - point + 0x7fffffu) >> 23u : 0u;
    return times < 31u ? times : 31u;
}
// What a warp has in global memory.
struct Back {
    Record record[MostRecords];
    std::uint32_t hit[2][MostRecords];
    Box box[MostRecords + 32u];
    Touch touch[MostContacts];
    // The cars' contacts: the first value, and the place * 16 + the shape * 2 + a face's own; after ordering the place alone.
    struct Tag { float first; std::uint32_t what; } tag[ContactsOfCar][32];
    std::uint32_t order[ContactsOfCar][32];  // what has no room in Block::touch
    std::uint32_t aside[4][32];  // Block::its, range and first, while hits are worked off and lists are left
    std::uint32_t stack[2][StackItems];  // while lists are made: where the trees go on, a node * 8 + the child (LeafBit: from the root), the region << 27 | the surface
};
constexpr std::uint32_t BackWords = sizeof(Back) / 4u;
// What a warp has in shared memory. The parts of a union are never in use together.
struct Block {
    union {
        struct { float region[6][32]; std::uint32_t top, hits, failed; };  // (while lists are made)
        // The cars: the car's box, where its list begins, its first part of 32 << 16 | the list's length.
        // Then what a stage of the search leaves for the next one: hits, (lane % 16) * 4096 + record, the lanes in order; pairs, a hit's number * 8 + shape, from place 32 on, and from the front on those that are left for the exact collision, 1 << 13 where it is the record's second triangle.
        // (the cars' numbers are in the place of the pairs: when the hits had no room for all lists they wait in Back::aside)
        struct { union { struct { Box its[32]; std::uint32_t range[32], first[32]; }; std::uint16_t pair[MostPairs]; }; std::uint16_t hit[MostHits]; };
        std::uint16_t touch[ContactsInShared][32];  // Back::tag, from the ordering to the end of the substep
    };
    union {
        float4 pose[32][4];  // the cars: the rotation's rows and where the region's center is from the car; the wheels' heights
        struct { float site[6][32]; std::uint32_t count[32], start[32], next[32]; };  // while lists are made: the regions, the lists' lengths and where they are
    };
    std::uint32_t heights[32];  // the cars: the wheels' heights in levels (Hot::levels), a byte each with its highest bit set
    struct alignas(16) { float x, y, z; std::uint32_t touches; } place[32];  // ... and how many contacts the cars have
};
static_assert(sizeof(Block) <= 5120u);  // (16 warps on a multiprocessor of an RTX card)
// What a car keeps of it from tick to tick.
struct Mine {
    GmVec3 lower{1.0f, 1.0f, 1.0f}, upper{-1.0f, -1.0f, -1.0f};  // the region that the list is good for
    std::uint32_t first = 0u, count = NoList;
};
// Places in a region, in steps: a box's lower side and its upper one, never too tight.
constexpr float BoxSteps = 500.0f;
constexpr std::uint32_t AboveSteps = 1u << 9u | 1u << 19u | 1u << 29u;
__device__ __forceinline__ std::uint32_t Down(float steps) { return static_cast<std::uint32_t>(fminf(fmaxf(steps - 0.08f, 0.0f), 511.0f)); }
__device__ __forceinline__ std::uint32_t Up(float steps) { return static_cast<std::uint32_t>(fminf(fmaxf(steps + 1.08f, 0.0f), 511.0f)); }
__device__ __forceinline__ float WheelAt(const float (&y)[4], std::uint32_t w) { return w < 2u ? (w == 0u ? y[0] : y[1]) : (w == 2u ? y[2] : y[3]); }

// near_scene.h's LevelOf, in all four bytes of a word. (a float from 2^23 on has the whole number in its lowest bits)
__device__ __forceinline__ float Unit(float value) {
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR) || !defined(__CUDACC__) || defined(__HIP_PLATFORM_AMD__)
    return value > 0.0f ? (value < 1.0f ? value : 1.0f) : 0.0f;
#else
    return __saturatef(value);
#endif
}
__device__ __forceinline__ std::uint32_t Level(float place, float scale, float begin) { return __float_as_uint(fmaf(Unit(fmaf(place, scale, begin)), MostLevel, 8388608.0f)); }
__device__ __forceinline__ std::uint32_t Levels(float place, float scale, float begin) { return Level(place, scale, begin) * 0x01010101u - 0x4b000000u; }

// The car's box in the world.
__device__ __forceinline__ void CarBox(const Car &car, const GmIso4 &pose, const float (&wheelY)[4], GmVec3 &lower, GmVec3 &upper) {
    const float least = fminf(fminf(wheelY[0], wheelY[1]), fminf(wheelY[2], wheelY[3])) - car.wheelHalf, most = fmaxf(fmaxf(wheelY[0], wheelY[1]), fmaxf(wheelY[2], wheelY[3])) + car.wheelHalf;
    const float low = fminf(car.low[1], least), high = fmaxf(car.high[1], most);
    const GmBoxAligned box = cd::TransformBox({{0.5f * (car.low[0] + car.high[0]), 0.5f * (low + high), 0.5f * (car.low[2] + car.high[2])},
                                               {0.5f * (car.high[0] - car.low[0]) + 0.002f, 0.5f * (high - low) + 0.002f, 0.5f * (car.high[2] - car.low[2]) + 0.002f}}, pose);
    lower = cd::Subtract(box.center, box.halfExtents);
    upper = cd::Add(box.center, box.halfExtents);
}

// Whether a surface is only turned: the triangles of others are tested exactly, always.
__device__ __forceinline__ bool Turned(const GmMat3 &r) {
    const auto off = [](const GmVec3 &a, const GmVec3 &b, float is) { return fabsf(cd::Dot(a, b) - is); };
    return fmaxf(fmaxf(off(r.basisX, r.basisX, 1.0f), off(r.basisY, r.basisY, 1.0f)), off(r.basisZ, r.basisZ, 1.0f)) < 2.2e-6f && fmaxf(fmaxf(off(r.basisX, r.basisY, 0.0f), off(r.basisY, r.basisZ, 0.0f)), off(r.basisZ, r.basisX, 0.0f)) < 2.2e-6f;
}

// (PlaceNearTriangle of the present list, for a flat piece) False: no shape in the region can touch it.
__device__ __forceinline__ bool PlacePiece(const Piece &piece, const GmIso4 &toWorld, const GmBoxAligned &region, float reach, float flatness, GmVec3 (&corners)[4], float &room, float &point, float &box) {
    constexpr float Epsilon = 1.1920928955078125e-7f;
    const auto length = [](const GmVec3 &v) { return quick::Root(fmaxf(cd::Dot(v, v), 1.0e-26f)); };
    const auto size = [](const GmVec3 &v) { return (fabsf(v.x) + fabsf(v.y)) + fabsf(v.z); };
    const auto most = [](float a, float b, float c, float d) { return fmaxf(fmaxf(a, b), fmaxf(c, d)); };
    const auto least = [](float a, float b, float c, float d) { return fminf(fminf(a, b), fminf(c, d)); };
    const GmVec3 start = cd::Subtract(cd::TransformPoint(toWorld, piece.corners[0]), region.center);
    const auto edge = [&](const GmVec3 &to) { return cd::TransformDirection(toWorld.rotation, cd::Subtract(to, piece.corners[0])); };
    const GmVec3 edge1 = edge(piece.corners[1]), edge2 = edge(piece.corners[2]), edge3 = edge(piece.corners[3]);
    corners[0] = start; corners[1] = cd::Add(start, edge1); corners[2] = cd::Add(start, edge2); corners[3] = cd::Add(start, edge3);
    const float tilted = __uint_as_float(piece.thin & 0xffff0000u), sides = __uint_as_float(piece.thin << 16u), bend = __uint_as_float(piece.bends & 0xffff0000u);
    // (any corner may be the one that the exact collision begins with)
    const float farthest = quick::Root(fmaxf(most(cd::Dot(corners[0], corners[0]), cd::Dot(corners[1], corners[1]), cd::Dot(corners[2], corners[2]), cd::Dot(corners[3], corners[3])), 1.0e-26f));
    const float far = farthest + length(region.halfExtents);
    room = point = box = cd::NearNoRoom;
    if (!(tilted < 1.0e12f)) return true;
    if constexpr (AnyCar) if (!Turned(toWorld.rotation) || !(__uint_as_float(piece.bends << 16u) * far < 0.0005f)) return true;   // Where a sphere is asked with the mesh's own normal, which has to be the triangle's; else nothing is known of it.
    const float common = 4.0f * Epsilon * (1.0f + size(region.center) + size(region.halfExtents) + 3.0f * size(toWorld.translation));
    const float corner = 7.0f * Epsilon * (2.0f * most(size(piece.corners[0]), size(piece.corners[1]), size(piece.corners[2]), size(piece.corners[3])) + far);
    const float tilt = 4.0f * Epsilon * flatness * tilted * far, near = 5.0e-5f * reach + 2.0e-6f * far;
    // How far the triangle that the exact collision sees can be from this one (its corners' errors), and for its box what its computed normal, which it takes for right, may be turned at the triangle's far end
    // (TriangleTurn at most, over 2 farthest: 4.7 epsilon * tilted * farthest, in the unit sphere's space at most 'flatness' times that), and how far the second triangle is from the first one's plane.
    const float own = near + corner * (3.0f + 2.0f * reach * sides) + tilt, turned = bend * (far + reach);
    point = common + 2.0f * (near + 3.0f * corner) + 0.001f;
    box = point + 1.25f * tilt + turned;
    room = common + 2.0f * own + turned + 0.001f;   // ('own' of the plane that the sieve makes, of both triangles the first one's, and of the one that the exact collision makes)
    if (!(common + own + turned < 0.9f * cd::NearPlaneRoundings)) return true;
    const GmVec3 cross = cd::Cross(edge1, edge2), direction = cd::Scale(cross, quick::Inverse(length(cross)));
    const float distance = cd::Dot(direction, start);
    const float across = (fabsf(direction.x) * region.halfExtents.x + fabsf(direction.y) * region.halfExtents.y) + fabsf(direction.z) * region.halfExtents.z;
    const auto apart = [&](float a, float b, float c, float d, float half) { return (least(a, b, c, d) > half + box) | (most(a, b, c, d) < -(half + box)); };
    return !((across - distance < -cd::NearPlaneRoom) | (-across - distance > reach + cd::NearPlaneRoom) | apart(corners[0].x, corners[1].x, corners[2].x, corners[3].x, region.halfExtents.x) |
             apart(corners[0].y, corners[1].y, corners[2].y, corners[3].y, region.halfExtents.y) | apart(corners[0].z, corners[1].z, corners[2].z, corners[3].z, region.halfExtents.z));
}

__device__ __forceinline__ void WriteRecord(Record *to, const Record &from) {
    uint4 w[4];
    __builtin_memcpy(w, &from, sizeof w);
#pragma unroll
    for (std::uint32_t k = 0u; k < 4u; ++k) reinterpret_cast<uint4 *>(to)[k] = w[k];
}

// New lists for all cars of the warp that are still driving.
__device__ __noinline__ static void MakeLists(const CudaPackedSceneHeader *packed, const Node *nodes, std::uint32_t root, float reach, float flatness, Block &b, Back *back, bool alive, const GmVec3 &lower,
                                       const GmVec3 &upper, Mine &mine) {
    const std::uint32_t lane = threadIdx.x;
    const auto *places = cd::SceneSection<CudaSceneSurfacePlace>(packed, packed->surfacePlaces);
    const auto *pieces = reinterpret_cast<const Piece *>(nodes);
    NEAR_ROUND(10, 1);
    // Who shares with whom. (the records are not needed any more)
    float (*const boxes)[32] = b.region;
    auto &stack = back->stack;
    const float farthest = fmaxf(fmaxf(fmaxf(fabsf(lower.x), fabsf(upper.x)), fmaxf(fabsf(lower.y), fabsf(upper.y))), fmaxf(fabsf(lower.z), fabsf(upper.z)));
    const bool good = alive && farthest < 60000.0f && lower.x < upper.x && lower.y < upper.y && lower.z < upper.z;
    boxes[0][lane] = lower.x; boxes[1][lane] = lower.y; boxes[2][lane] = lower.z; boxes[3][lane] = upper.x; boxes[4][lane] = upper.y; boxes[5][lane] = upper.z;
    b.count[lane] = 0u;
    __syncthreads();
    std::uint32_t left = __ballot_sync(0xffffffffu, good), members = 0u, site = 0u, sites = 0u;
    const GmVec3 center = cd::Scale(cd::Add(lower, upper), 0.5f);
    while (left != 0u) {
        const std::uint32_t leader = cd::LowestBit(left);
        const GmVec3 there = {0.5f * (boxes[0][leader] + boxes[3][leader]), 0.5f * (boxes[1][leader] + boxes[4][leader]), 0.5f * (boxes[2][leader] + boxes[5][leader])};
        const bool joins = (left >> lane & 1u) != 0u && (lane == leader || (fabsf(center.x - there.x) < NEAR_SITE && fabsf(center.y - there.y) < NEAR_SITE && fabsf(center.z - there.z) < NEAR_SITE));
        const std::uint32_t with = __ballot_sync(0xffffffffu, joins);
        if (joins) { members = with; site = sites; }
        left &= ~with;
        ++sites;
    }
    GmVec3 low = lower, high = upper;
    for (std::uint32_t bits = members; bits != 0u; bits &= bits - 1u) {
        const std::uint32_t j = cd::LowestBit(bits);
        low = {fminf(low.x, boxes[0][j]), fminf(low.y, boxes[1][j]), fminf(low.z, boxes[2][j])};
        high = {fmaxf(high.x, boxes[3][j]), fmaxf(high.y, boxes[4][j]), fmaxf(high.z, boxes[5][j])};
    }
    if (members != 0u && lane == cd::LowestBit(members)) {
        b.site[0][site] = low.x; b.site[1][site] = low.y; b.site[2][site] = low.z; b.site[3][site] = high.x; b.site[4][site] = high.y; b.site[5][site] = high.z;
    }
    if (lane < sites) { stack[0][lane] = LeafBit; stack[1][lane] = lane << SiteShift | NoSurface; }
    if (lane == 0u) { b.top = root == NoNode ? 0u : sites; b.hits = 0u; b.failed = 0u; }
    __syncthreads();
    const auto region = [&b](std::uint32_t at) {
        const GmVec3 l = {b.site[0][at], b.site[1][at], b.site[2][at]}, h = {b.site[3][at], b.site[4][at], b.site[5][at]};
        GmBoxAligned box = {cd::Scale(cd::Add(l, h), 0.5f), cd::Scale(cd::Subtract(h, l), 0.5f)};
        cd::ExpandBoundsForRounding(box);
        return box;
    };
    // Down the trees: every thread takes a node from the stack.
    for (;;) {
        const std::uint32_t top = b.top;
        const bool failed = b.failed != 0u;
        __syncthreads();
        if (top == 0u || failed) break;
        NEAR_ROUND(11, 1);
        const std::uint32_t fits = top < StackItems ? (StackItems - top) / 7u : 0u, most = fits < 32u ? (fits != 0u ? fits : 1u) : 32u;
        const std::uint32_t take = top < most ? top : most;   // (each may leave eight for one)
        const bool have = lane < take;
        std::uint32_t at = 0u, where = 0u;
        if (have) { at = stack[0][top - 1u - lane]; where = stack[1][top - 1u - lane]; }
        if (lane == 0u) b.top = top - take;
        __syncthreads();
        if (have) {
            // (what is the child, and whose, is read here, by all threads at once, and not where it is put on the stack, one after the other)
            const bool first = (at & LeafBit) != 0u;
            const Node *const from = nodes + (first ? 0u : at >> 3u);
            const std::uint32_t child = from->child[at & 7u], its = from->surface[at & 7u];
            if ((where & NoSurface) == NoSurface && !first) where = (where & ~NoSurface) | its;
            at = first ? root : child;
            const Node node = cd::ReadScene(nodes + at);
            const std::uint32_t surface = where & NoSurface;
            GmBoxAligned box = region(where >> SiteShift);
            if (surface != NoSurface) {
                box = cd::TransformBox(box, places[surface].worldToLocal);
                cd::ExpandBoundsForRounding(box);
            }
            const GmVec3 l = cd::Subtract(box.center, box.halfExtents), h = cd::Add(box.center, box.halfExtents);
            std::uint32_t inner = 0u, leaf = 0u;
#pragma unroll
            for (std::uint32_t k = 0u; k < 8u; ++k) {
                const bool meets = node.lowX[k] <= h.x && node.highX[k] >= l.x && node.lowY[k] <= h.y && node.highY[k] >= l.y && node.lowZ[k] <= h.z && node.highZ[k] >= l.z && node.child[k] != NoNode;
                if (meets) ((node.child[k] & LeafBit) != 0u ? leaf : inner) |= 1u << k;
            }
            if (inner != 0u) {
                std::uint32_t slot = atomicAdd(&b.top, static_cast<std::uint32_t>(__popc(inner)));
                if (slot + __popc(inner) > StackItems) b.failed = 1u;
                else for (; inner != 0u; inner &= inner - 1u, ++slot) {
                    const std::uint32_t k = cd::LowestBit(inner);
                    stack[0][slot] = at << 3u | k;
                    stack[1][slot] = where;
                }
            }
            if (leaf != 0u) {
                atomicAdd(&b.count[where >> SiteShift], static_cast<std::uint32_t>(__popc(leaf)));
                std::uint32_t slot = atomicAdd(&b.hits, static_cast<std::uint32_t>(__popc(leaf)));
                if (slot + __popc(leaf) > MostRecords) b.failed = 1u;
                else for (; leaf != 0u; leaf &= leaf - 1u, ++slot) {
                    back->hit[0][slot] = where;
                    back->hit[1][slot] = at << 3u | cd::LowestBit(leaf);
                }
            }
        }
        __syncthreads();
    }
    mine.lower = {1.0f, 1.0f, 1.0f}; mine.upper = {-1.0f, -1.0f, -1.0f}; mine.first = 0u; mine.count = NoList;
    if (members != 0u) { mine.lower = low; mine.upper = high; }
    if (b.failed != 0u) return;  // (they walk through the scene until they leave their regions)
    const std::uint32_t hits = b.hits;
    __syncthreads();
    if (hits > MostRecords - 32u) { __syncthreads(); if (lane == 0u) b.failed = 2u; __syncthreads(); return; }
    NEAR_ROUND(12, hits); NEAR_ROUND(13, (hits + 31u) / 32u);
    // By site; the order in a site does not matter: a contact keeps where the walk through the whole scene comes to its triangle (Touch::record).
    std::uint32_t before = 0u;
    for (std::uint32_t j = 0u; j < lane; ++j) before += (b.count[j] + 1u) & ~1u;   // (even: Part reads two boxes in one)
    __syncthreads();
    b.start[lane] = before; b.next[lane] = before;
    __syncthreads();
    for (std::uint32_t i = lane; i < hits; i += 32u) {
        const std::uint32_t where = back->hit[0][i], surface = where & NoSurface, at = where >> SiteShift;
        const std::uint32_t from = back->hit[1][i];
        const Piece piece = cd::ReadScene(pieces + (nodes[from >> 3u].child[from & 7u] & ~LeafBit));
        const GmIso4 toWorld = cd::ReadScene(places + surface).localToWorld;
        const std::uint32_t rank = atomicAdd(&b.next[at], 1u);
        GmVec3 corners[4];
        float room, point, box;
        const bool near = PlacePiece(piece, toWorld, region(at), reach, flatness, corners, room, point, box);
        const GmVec3 &p0 = corners[0], &p1 = corners[1], &p2 = corners[2], &p3 = corners[3];
        Record record;
        record.corners[0] = p0; record.corners[1] = p1; record.corners[2] = p2; record.corners[3] = p3;
        record.rooms = Rooms(room, point);
        record.second = piece.second; record.cell = piece.cell; record.surface = surface | Doublings(record.rooms, box) << SiteShift;
        WriteRecord(back->record + rank, record);
        std::uint32_t least = 0u, most = 0u;
        const auto axis = [&](float x, float y, float z, float w, float low, float high, std::uint32_t shift) {
            const float steps = BoxSteps * quick::Inverse(high - low), half = 0.5f * (low + high) - low;
            least |= Down((fminf(fminf(x, y), fminf(z, w)) - box + half) * steps) << shift;
            most |= Up((fmaxf(fmaxf(x, y), fmaxf(z, w)) + box + half) * steps) << shift;
        };
        axis(p0.x, p1.x, p2.x, p3.x, b.site[0][at], b.site[3][at], 0u);
        axis(p0.y, p1.y, p2.y, p3.y, b.site[1][at], b.site[4][at], 10u);
        axis(p0.z, p1.z, p2.z, p3.z, b.site[2][at], b.site[5][at], 20u);
        if (!near) { least = AboveSteps - (1u | 1u << 10u | 1u << 20u); most = 0u; }
        const Box its = {least, most | AboveSteps};
        back->box[rank] = its;
    }
    __syncthreads();
    if (members != 0u) { mine.first = b.start[site]; mine.count = b.count[site]; }
    __syncthreads();
}

// About 1 / the root (12 bits and more), of a value above 0.
__device__ __forceinline__ float NearRoot(float value) {
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR) || !defined(__CUDACC__) || defined(__HIP_PLATFORM_AMD__)
    return 1.0f / sqrtf(value);
#else
    float near;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(near) : "f"(value));
    return near;
#endif
}
__device__ __forceinline__ float Dot3(float ax, float ay, float az, float bx, float by, float bz) { return fmaf(az, bz, fmaf(ay, by, ax * bx)); }  // (not for the exact arithmetic)
__device__ __forceinline__ float3 Cross3(const float3 &a, const float3 &b) { return make_float3(fmaf(a.y, b.z, -(a.z * b.y)), fmaf(a.z, b.x, -(a.x * b.z)), fmaf(a.x, b.y, -(a.y * b.x))); }

// What a triangle's normal may turn by rounding, times its two sides at the corner that it is made from over their cross product: each of its axes is a difference of two products of differences, off by 4 halves of an
// epsilon of both products, which are 1.155 of the sides' product at the most; the exact collision's normal and the one here, 5.6e-7 in all.
constexpr float TriangleTurn = 6.0e-7f;
// Where the shape is the unit sphere: false only if the exact collision finds no contact. It finds one only where the triangle comes to the center as near as 1 (whatever way its three edges are asked), but
// for the errors of the corners (point) and of the normal that it makes from them: a thin triangle's normal turns by rounding, which moves the plane at the far end by 'turned' at the most (from whichever corner it is made).
__device__ __forceinline__ bool ReachesUnit(const GmVec3 &corner0, const GmVec3 &corner1, const GmVec3 &corner2, float plane, float point) {
    const GmVec3 corners[3] = {corner0, corner1, corner2};
    const GmVec3 edges[3] = {cd::Subtract(corners[1], corners[0]), cd::Subtract(corners[2], corners[1]), cd::Subtract(corners[0], corners[2])};
    const float3 normal = Cross3(make_float3(edges[0].x, edges[0].y, edges[0].z), make_float3(-edges[2].x, -edges[2].y, -edges[2].z));
    const auto dot = [](const GmVec3 &a, const GmVec3 &b) { return Dot3(a.x, a.y, a.z, b.x, b.y, b.z); };
    const float normalSquared = Dot3(normal.x, normal.y, normal.z, normal.x, normal.y, normal.z), before = -Dot3(corners[0].x, corners[0].y, corners[0].z, normal.x, normal.y, normal.z), beforeSquared = before * before;
    const float lengths[3] = {dot(edges[0], edges[0]), dot(edges[1], edges[1]), dot(edges[2], edges[2])};
    const float turning = ((lengths[0] + lengths[1]) + lengths[2]) * (lengths[0] * lengths[1] + (lengths[0] + lengths[1]) * lengths[2]), turned = TriangleTurn * turning * NearRoot(turning) * NearRoot(normalSquared);
    const float reach = 1.0f + point + turned, reachSquared = reach * reach * 1.0001f, along = reachSquared * normalSquared - beforeSquared;
    const float squares[3] = {dot(corners[0], corners[0]), dot(corners[1], corners[1]), dot(corners[2], corners[2])};
    // (every one of these is false where something is not a number)
    bool away = along < 0.0f || (before < 0.0f && beforeSquared > plane * plane * normalSquared), outside = false, comes = false;
#pragma unroll
    for (std::uint32_t k = 0u; k < 3u; ++k) {
        const GmVec3 &corner = corners[k], &edge = edges[k];
        const float3 out = Cross3(make_float3(edge.x, edge.y, edge.z), normal);
        const float beyond = -Dot3(corner.x, corner.y, corner.z, out.x, out.y, out.z), onEdge = -dot(corner, edge);
        const bool beyondIt = beyond > 0.0f, tooFar = beyond * beyond > lengths[k] * along;
        // The triangle's nearest point is on an edge that the center is outside of: at one of its ends, or between them.
        // (no reference to one of the two: that puts the corners into the thread's memory. Nor a branch: && and || would be one)
        const bool first = onEdge < 0.0f;
        const float square = first ? squares[k] : squares[k == 2u ? 0u : k + 1u];
        const bool endTooFar = (first | (onEdge > lengths[k])) & (square > reachSquared);
        away = away | (beyondIt & tooFar);
        outside = outside | beyondIt;
        comes = comes | (beyondIt & !endTooFar);
    }
    return !away & (!outside | comes);
}

// cd::BoundsIntersect without branches.
__device__ __forceinline__ bool Meet(const GmBoxAligned &a, const GmBoxAligned &b) {
    return !((b.halfExtents.z + a.halfExtents.z < fabsf(b.center.z - a.center.z)) | (b.halfExtents.y + a.halfExtents.y < fabsf(b.center.y - a.center.y)) | (b.halfExtents.x + a.halfExtents.x < fabsf(b.center.x - a.center.x)));
}

// The half extents of cd::TransformBox.
__device__ __forceinline__ GmVec3 Halves(const GmMat3 &r, const GmVec3 &half) {
    return {(fabsf(r.basisX.x) * half.x + fabsf(r.basisY.x) * half.y) + fabsf(r.basisZ.x) * half.z, (fabsf(r.basisX.y) * half.x + fabsf(r.basisY.y) * half.y) + fabsf(r.basisZ.y) * half.z,
            (fabsf(r.basisX.z) * half.x + fabsf(r.basisY.z) * half.y) + fabsf(r.basisZ.z) * half.z};
}
// cd::TransformPoint(at, {0, 0, 0}): the translation, plus a zero with a sign (as in Stretched).
__device__ __forceinline__ GmVec3 FromZero(const GmIso4 &at) {
    const auto zero = [](float a, float b, float c) { return __uint_as_float(__float_as_uint(a) & __float_as_uint(b) & __float_as_uint(c) & 0x80000000u); };
    const GmMat3 &r = at.rotation;
    return {zero(r.basisX.x, r.basisY.x, r.basisZ.x) + at.translation.x, zero(r.basisX.y, r.basisY.y, r.basisZ.y) + at.translation.y, zero(r.basisX.z, r.basisY.z, r.basisZ.z) + at.translation.z};
}

}  // namespace nearlist
#include "simulation/backends/cuda/core/near_exact.cuh"
namespace nearlist {
// The present way's CollideLeaf<false> and UnitSphereTriangleQuery, to the bit: the triangle against the unit sphere around 0. Its three edges are asked by one piece of code, and what is
// found is made into a contact by one, whether it is an end of an edge, a place on it or the face.
// (quick.cuh's ranges: the squares asked for a root are above 1e-10 or are 1 - height^2, which is 0 or 2^-24 at least; a shape's radius is above 1 cm and a corner is within 60 km, so that no square comes to 2^100
// and no root to 2^60; what is divided by is a root above 1e-5. Not a number fails every test, as in the present way.)
__device__ __forceinline__ bool UnitContact(GmVec3 start, GmVec3 end, GmVec3 last, GmVec3 &face, cd::SphereContact &contact) {
    const GmVec3 edge01 = cd::Subtract(end, start), edge02 = cd::Subtract(last, start);
    const GmVec3 cross = {edge02.z * edge01.y - edge02.y * edge01.z, edge01.z * edge02.x - edge02.z * edge01.x, edge01.x * edge02.y - edge02.x * edge01.y};
    const float crossSquared = (cross.y * cross.y + cross.x * cross.x) + cross.z * cross.z;
    bool good = crossSquared > cd::DirectionEpsilonSquared;
    face = cd::Scale(cross, quick::InverseRoot(crossSquared));
    const GmVec3 none = {0.0f, 0.0f, 0.0f};
    const float height = cd::Dot(cd::Subtract(none, start), face);
    good = good & !((1.0f < height) | (height < 0.0f));   // (no early end: the values then are the same names on every way, and need no moves)
    const float under = 1.0f - height * height, reach = under > 0.0f ? quick::Root(under) : 0.0f;
    const GmVec3 foot = cd::Add(none, cd::Scale(face, -height));
    bool beside = false;
    float beyond = 0.0f;
    GmVec3 along, out, from;
#pragma unroll 1
    for (std::uint32_t edge = 0u; edge < 3u; ++edge) {
        along = cd::Subtract(end, start);
        const float square = cd::Dot(along, along);
        if (cd::DirectionEpsilonSquared < square) along = cd::Scale(along, quick::InverseRoot(square));
        out = cd::Cross(along, face); from = cd::Subtract(foot, start);
        beyond = cd::Dot(from, out);
        beside = beyond > 0.0f;
        if (beside) break;
        const GmVec3 before = start;
        start = end; end = last; last = before;
    }
    // Outside of an edge: farther than it reaches, or before its start, or on it, or behind its end. (all by choice, no branches: a thread's own way through here would cost every other's time)
    const bool nothing = beside & (reach < beyond), atStart = cd::Dot(from, along) < 0.0f, on = !atStart & !(0.0f < cd::Dot(cd::Subtract(foot, end), along));
    const GmVec3 onEdge = cd::Add(foot, cd::Scale(out, -beyond));
    const auto choose = [&](float face, float start, float on_, float end) { return !beside ? face : atStart ? start : on ? on_ : end; };
    const GmVec3 point = {choose(foot.x, start.x, onEdge.x, end.x), choose(foot.y, start.y, onEdge.y, end.y), choose(foot.z, start.z, onEdge.z, end.z)};
    contact.point = point;
    contact.primary = !beside;
    // (no branch for the face: the threads that found one would go on alone)
    const GmVec3 toCenter = cd::Subtract(none, point);
    float square = cd::Dot(toCenter, toCenter);
    float distance = quick::Root(square);
    if (beside & !atStart & !on) { square = distance; distance = quick::Root(distance); }  // (as the present way has it)
    const bool found = !beside ? height > 0.0f : !(nothing | (!on & (1.0f < square)) | !((on ? cd::CollisionDistance : cd::DirectionEpsilonSquared) < square));
    const float inverse = quick::Inverse(distance);
    const GmVec3 away = cd::Scale(toCenter, inverse);
    const float by = !beside ? height - 1.0f : cd::Dot(cd::Scale(toCenter, (distance - 1.0f) * inverse), face);
    contact.normal = {beside ? away.x : face.x, beside ? away.y : face.y, beside ? away.z : face.z};
    contact.separation = cd::Scale(face, by);
    return good & found;
}
// Compose(DiagonalTransform(scale, 0), {turn, ..}).rotation: a product with 0 leaves its sign only, which matters where the sum is 0.
__device__ __forceinline__ GmMat3 Stretched(const GmMat3 &turn, const GmVec3 &scale) {
    const auto zero = [](float a, float b) { return __uint_as_float(__float_as_uint(a) & __float_as_uint(b) & 0x80000000u); };
    const auto row = [&](const GmVec3 &a, const GmVec3 &b, const GmVec3 &c, float by) { return GmVec3{fmaf(a.x, by, zero(b.x, c.x)), fmaf(a.y, by, zero(b.y, c.y)), fmaf(a.z, by, zero(b.z, c.z))}; };
    return {row(turn.basisX, turn.basisY, turn.basisZ, scale.x), row(turn.basisY, turn.basisX, turn.basisZ, scale.y), row(turn.basisZ, turn.basisX, turn.basisY, scale.z)};
}

__device__ __forceinline__ std::uint32_t MostOf(std::uint32_t v) {
#pragma unroll
    for (std::uint32_t k = 1u; k < 32u; k <<= 1u) { const std::uint32_t o = __shfl_xor_sync(0xffffffffu, v, k); if (o > v) v = o; }
    return v;
}
// The pools of a warp, worked off by all its threads in step, a full round of 32 at a time: what is left waits for the next records. One round in each turn of
// the one loop in Run, so every stage is there once.
__device__ __forceinline__ Named ReadNamed(const Named *from) {
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
    return *from;
#else
    const uint2 v = *reinterpret_cast<const uint2 *>(from);
    return {v.x, v.y};
#endif
}
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
#define NEAR_TABLE(i, n) gTab[i] += (n)
inline long gTab[8]; inline long byTable = 0, byLists = 0;
#else
#define NEAR_TABLE(i, n) ((void)0)
#endif
__device__ __noinline__ static void ExactOthers(const CudaPackedSceneHeader *packed, const Car &car, const Scene &parts, Block &b, Back *back, const std::uint32_t *pool, std::uint32_t count, std::uint32_t &touches, bool &room);
struct Search {
    const CudaPackedSceneHeader *packed;
    const Car &car;
    const Scene &parts;
    Block &b;
    Back *back;
    std::uint32_t lane, before, touches = 0u;
    struct Asked { std::uint32_t pair, hit; };
    bool room = true;
    const AnyShapes *any = nullptr;   // (of the wide core)
    const Kind *kinds = nullptr;      // (the same: null, or one for each set of the car's numbers; the number of a car's is above its count of contacts)
    template <bool Kinds> __device__ __forceinline__ const Car &CarOf(std::uint32_t whose) const { if constexpr (Kinds) return kinds[b.place[whose].touches >> 16u].car; else return car; }
    template <bool Kinds> __device__ __forceinline__ const AnyShapes &AnyOf(std::uint32_t whose) const { if constexpr (Kinds) return kinds[b.place[whose].touches >> 16u].any; else return *any; }
#ifdef CORE_TIMES
    col::CudaCollisionSearchScratch *times = nullptr;
#endif

    __device__ __forceinline__ void Publish(const Mine &mine, const GmIso4 &pose, const float (&wheelY)[4], std::uint32_t kind = 0u) {
        const GmMat3 &r = pose.rotation;
        const GmVec3 from = cd::Subtract(cd::Scale(cd::Add(mine.lower, mine.upper), 0.5f), pose.translation);
        b.pose[lane][0] = make_float4(r.basisX.x, r.basisX.y, r.basisX.z, from.x);
        b.pose[lane][1] = make_float4(r.basisY.x, r.basisY.y, r.basisY.z, from.y);
        b.pose[lane][2] = make_float4(r.basisZ.x, r.basisZ.y, r.basisZ.z, from.z);
        b.pose[lane][3] = make_float4(wheelY[0], wheelY[1], wheelY[2], wheelY[3]);
        const Hot &hot = kinds != nullptr ? kinds[kind].car.hot : car.hot;
        const float (&n)[4] = hot.levels[3];
        const auto level = [&](std::uint32_t w) { return Level(wheelY[w], n[0], hot.begin) & 0x7fu; };
        b.heights[lane] = (level(0u) | level(1u) << 8u | level(2u) << 16u | level(3u) << 24u) | 0x80808080u;
        b.place[lane].x = pose.translation.x; b.place[lane].y = pose.translation.y; b.place[lane].z = pose.translation.z; b.place[lane].touches = kind << 16u;
    }
    // (what the exact test alone asks of a car)
    __device__ __forceinline__ void PublishPlace(const GmIso4 &pose, const float (&wheelY)[4]) {
        const GmMat3 &r = pose.rotation;
        b.pose[lane][0] = make_float4(r.basisX.x, r.basisX.y, r.basisX.z, Clean(r) ? 1.0f : 0.0f);
        b.pose[lane][1] = make_float4(r.basisY.x, r.basisY.y, r.basisY.z, 0.0f);
        b.pose[lane][2] = make_float4(r.basisZ.x, r.basisZ.y, r.basisZ.z, 0.0f);
        b.pose[lane][3] = make_float4(wheelY[0], wheelY[1], wheelY[2], wheelY[3]);
        b.place[lane].x = pose.translation.x; b.place[lane].y = pose.translation.y; b.place[lane].z = pose.translation.z;
    }
    // No zero in it, nor a number so small that a product with it could become one.
    __device__ __forceinline__ static bool Clean(const GmMat3 &r) {
        const auto least = [](const GmVec3 &v) { return fminf(fminf(fabsf(v.x), fabsf(v.y)), fabsf(v.z)); };
        return fminf(fminf(least(r.basisX), least(r.basisY)), least(r.basisZ)) > 1.0e-20f;
    }
    // Where a car's shape is, by the exact code's own operations.
    template <bool Kinds>
    __device__ __forceinline__ GmIso4 ShapeWorld(std::uint32_t whose, const Shape &shape, std::uint32_t s) const {
        const float4 *const p = b.pose[whose];
        const float4 r0 = p[0], r1 = p[1], r2 = p[2];
        const GmVec3 t = {b.place[whose].x, b.place[whose].y, b.place[whose].z};
        const GmIso4 inCar = {{{shape.axis[0], shape.axis[1], shape.axis[2]}, {shape.axis[3], shape.axis[4], shape.axis[5]}, {shape.axis[6], shape.axis[7], shape.axis[8]}},
                              {shape.center[0], shape.wheel < 4u ? reinterpret_cast<const float *>(p + 3)[shape.wheel] : shape.center[1], shape.center[2]}};
        if constexpr (AnyCar) {
            GmIso4 on = {{{r0.x, r0.y, r0.z}, {r1.x, r1.y, r1.z}, {r2.x, r2.y, r2.z}}, {t.x, t.y, t.z}}, its = inCar;
            const AnyShapes &shapes = AnyOf<Kinds>(whose);
            std::uint32_t parents = shapes.parents[s];
            if (parents != 0u) its = shapes.local[s];
            for (; parents != 0u; parents >>= 8u) on = cd::Compose(shapes.local[(parents & 255u) - 1u], on);
            return cd::Compose(its, on);
        }
        return cd::Compose(inCar, GmIso4{{{r0.x, r0.y, r0.z}, {r1.x, r1.y, r1.z}, {r2.x, r2.y, r2.z}}, {t.x, t.y, t.z}});
    }

    // 4. The exact collision.
    template <bool Kinds>
    __device__ __forceinline__ void Exact(std::uint32_t from, std::uint32_t pooled, const Asked &it, const Place &where) {
        Exact<Kinds>(from, pooled, it.hit >> 12u, it.pair & 7u, Named{where.surface & NoSurface, (it.pair >> 13u & 1u) != 0u ? where.second & NoSurface : where.cell});
    }
    template <bool Kinds>
    __device__ __forceinline__ void Exact(std::uint32_t from, std::uint32_t pooled, std::uint32_t whose, std::uint32_t hotShape, const Named &named) {
        const auto *const places = parts.places; const auto *const leaves = parts.leaves; const auto *const materials = parts.materials;
        bool found = false, trigger = false, listed = true, sphere = false;
        Touch touch;
        std::uint32_t s = 0u, material = 0u;
        cd::SphereContact contact;
        GmVec3 face, radii, inverseRadii, back1;
        GmIso4 toMesh, toWorld;
        {   // (no branches here: a thread without work of its own does the first pair again, and says nothing)
            const Car &own = CarOf<Kinds>(whose);
            s = own.hot.shape[hotShape];
            const std::uint32_t cell = named.cell, surface = named.surface;
            const Shape &shape = own.shape[s];
            const GmIso4 shapeWorld = ShapeWorld<Kinds>(whose, shape, s);
            radii = {shape.radius[0], shape.radius[1], shape.radius[2]}; inverseRadii = {shape.perRadius[0], shape.perRadius[1], shape.perRadius[2]};
            const CudaSceneSurfacePlace place = cd::ReadScene(places + surface);
            const CudaSceneMeshLeaf leaf = cd::ReadScene(leaves + cell);
            const Ground its = cd::ReadScene(parts.ground + surface);
            // (cd::PlaceShapeOnMesh; the box of what is around 0 has its place for its center)
            toMesh = cd::Compose(shapeWorld, place.worldToLocal);
            GmIso4 toUnit = cd::Inverse(toMesh);
            back1 = toUnit.translation;
            cd::ScaleRows(toUnit, inverseRadii);
            const auto box = [&](const GmIso4 &at) { return GmBoxAligned{at.translation, Halves(at.rotation, radii)}; };
            const bool meets = Meet(box(shapeWorld), place.worldBounds) & Meet(box(toMesh), leaf.bounds);
            const bool touching = UnitContact(cd::TransformPoint(toUnit, leaf.vertices[0]), cd::TransformPoint(toUnit, leaf.vertices[1]), cd::TransformPoint(toUnit, leaf.vertices[2]), face, contact);
            found = (from + lane < pooled) & meets & touching;
            if constexpr (AnyCar) found = found & ((AnyOf<Kinds>(whose).spheres >> s & 1u) == 0u);
            toWorld = place.localToWorld;
            const std::uint32_t local = cd::LocalMaterialIndex(GmLocalMaterialIndex::FromIndex(static_cast<std::uint16_t>(leaf.material)));
            listed = local < its.materialCount; material = its.firstMaterial + local;
            trigger = place.contactRank >> 29u == 0u;
            touch.surface = surface; touch.actor = place.actorIndex; touch.record = its.order + cell;
        }
        if constexpr (AnyCar) if (from + lane < pooled && (AnyOf<Kinds>(whose).spheres >> s & 1u) != 0u) {   // (a sphere: all of its contact here)
            const std::uint32_t cell = named.cell, surface = named.surface;
            const GmIso4 shapeWorld = ShapeWorld<Kinds>(whose, CarOf<Kinds>(whose).shape[s], s);
            const CudaSceneSurfacePlace place = cd::ReadScene(places + surface);
            const CudaSceneMeshLeaf leaf = cd::ReadScene(leaves + cell);
            if (cd::BoundsIntersect(cd::TransformBox({{0.0f, 0.0f, 0.0f}, radii}, shapeWorld), place.worldBounds)) {
                const cd::ShapeOnMesh placed = cd::PlaceShapeOnMesh<true>(place.worldToLocal, radii, {}, shapeWorld);
                cd::SphereContact its;
                GmVec3 normal = cd::ReadScene(cd::SceneSection<CudaSceneMeshLeafNormal>(packed, packed->meshLeafNormals) + cell).normal;
                if (cd::BoundsIntersect(placed.box, leaf.bounds) && cd::CollideLeaf<true>(placed, radii.y, leaf.vertices, normal, its)) {
                    touch.normal = cd::TransformDirection(place.localToWorld.rotation, its.normal);
                    touch.separation = cd::TransformDirection(place.localToWorld.rotation, its.separation);
                    touch.point = cd::TransformPoint(place.localToWorld, its.point);
                    touch.face = normal;
                    contact.primary = its.primary;
                    found = sphere = true;
                }
            }
        }
        const std::uint32_t who = __ballot_sync(0xffffffffu, found);   // (and here they are together again, whatever they found)
        if (found) {
            material = listed ? materials[material] : static_cast<std::uint32_t>(EPlugSurfaceMaterialId_Concrete);
            if (!AnyCar || !sphere) {
                // (AddLeafContact)
                const GmIso4 again = {toMesh.rotation, cd::TransformDirection(toMesh.rotation, cd::Negate(back1))};   // cd::Inverse(cd::Inverse(toMesh))
                const GmIso4 contactToWorld = cd::Compose(GmIso4{Stretched(again.rotation, radii), FromZero(again)}, toWorld);
                const GmMat3 normalToWorld = cd::Compose(Stretched(again.rotation, inverseRadii), toWorld.rotation);
                touch.point = cd::TransformPoint(contactToWorld, contact.point);
                touch.normal = cd::TransformEllipsoidNormal(contact.normal, normalToWorld);
                const float square = cd::Dot(touch.normal, touch.normal);
                if (cd::DirectionEpsilonSquared < square) touch.normal = cd::Scale(touch.normal, quick::InverseRoot(square));
                touch.separation = cd::TransformDirection(contactToWorld.rotation, contact.separation);
                touch.face = face;
            }
            touch.what = material | (contact.primary ? 1u << 8u : 0u) | s << 9u | (trigger ? 1u << 12u : 0u);
            Say<Kinds>(touch, whose, who);
        }
        touches += __popc(who);
        if (lane == 0u) NEAR_TABLE(7, __popc(who));
        NEAR_ROUND(6, pooled - from < 32u ? pooled - from : 32u); NEAR_ROUND(7, 1);
        if (touches > MostContacts) room = false;
    }

    // A contact of the lanes in 'who' put down.
    template <bool Kinds> __device__ __forceinline__ void Say(const Touch &touch, std::uint32_t whose, std::uint32_t who) {
        const std::uint32_t at = touches + __popc(who & before);
        const std::uint32_t slot = Kinds ? atomicAdd(&b.place[whose].touches, 1u) & 0xffffu : atomicAdd(&b.place[whose].touches, 1u);
        if (at < MostContacts && slot < ContactsOfCar) {
            uint4 w[4];
            __builtin_memcpy(w, &touch, sizeof w);
            uint4 *const to = reinterpret_cast<uint4 *>(back->touch + at);
#pragma unroll
            for (std::uint32_t k = 0u; k < 4u; ++k) to[k] = w[k];
            back->tag[slot][whose] = {touch.point.x, at << 4u | (touch.what >> 9u & 7u) << 1u | (touch.what >> 8u & 1u)};
        }
    }
    // The same with what the map table says of a triangle, where near_exact.cuh knows the way (a word of RunTable's: the face, the shape << 24, the car << 27). The others are put to the front of the pool, 'strange' of them.
    __device__ __forceinline__ void ExactFace(std::uint32_t from, std::uint32_t count, std::uint32_t it, const MapFace &face, std::uint32_t *pool, std::uint32_t &strange) {
        const std::uint32_t whose = it >> 27u, h = it >> 24u & 7u, s = car.hot.shape[h];
        const Shape &shape = car.shape[s];
        const float4 *const p = b.pose[whose];
        const float4 r0 = p[0], r1 = p[1], r2 = p[2];
        const GmMat3 r = {{r0.x, r0.y, r0.z}, {r1.x, r1.y, r1.z}, {r2.x, r2.y, r2.z}};
        const GmVec3 center = cd::TransformPoint({r, {b.place[whose].x, b.place[whose].y, b.place[whose].z}}, {shape.center[0], shape.wheel < 4u ? reinterpret_cast<const float *>(p + 3)[shape.wheel] : shape.center[1], shape.center[2]});
        const bool mine = from + lane < count, plain = (car.plain >> h & face.what >> 3u & 1u) != 0u && r0.w != 0.0f;   // (a thread without work of its own does the first one again, and says nothing)
        const bool other = mine & !plain;
        if (__any_sync(0xffffffffu, other)) { const std::uint32_t at = Places<1u>(other ? 1u : 0u, strange); if (other) pool[at] = it; }
        const LeanFound found = LeanContact(r, center, shape, false, face);
        const bool touching = mine & plain & found.found;
        const std::uint32_t who = __ballot_sync(0xffffffffu, touching);
        if (touching) {
            Touch touch;
            touch.normal = found.normal; touch.separation = found.separation; touch.point = found.point; touch.face = found.face;
            touch.what = face.corner[0].is | (found.primary ? 1u << 8u : 0u) | s << 9u | (face.what & 16u) << 8u;
            touch.surface = face.corner[1].is; touch.actor = face.actor; touch.record = face.record;
            Say<false>(touch, whose, who);
        }
        touches += __popc(who);
        NEAR_ROUND(8, count - from < 32u ? count - from : 32u); NEAR_ROUND(9, 1);
        if (touches > MostContacts) room = false;
    }

    // 3. The triangles against the ellipsoid. False: this round comes again when those that were found have gone through the last stage.
    template <bool Kinds>
    __device__ __forceinline__ bool Third(std::uint32_t from, std::uint32_t pairs, const Asked &it, const Record &t, std::uint32_t &pooled) {
        std::uint32_t found = 0u;
        if (from + lane < pairs) {
            const std::uint32_t h = it.pair & 7u;
            const float4 *const p = b.pose[it.hit >> 12u];
            const Car &car = CarOf<Kinds>(it.hit >> 12u);
            const float4 r0 = p[0], r1 = p[1], r2 = p[2];
            const Hot &hot = CarOf<Kinds>(it.hit >> 12u).hot;
            const float cx = hot.x[h], cy = h < 4u ? reinterpret_cast<const float *>(p + 3)[h] : hot.y[h], cz = hot.z[h], a = hot.unit[h][0], c = hot.unit[h][1], d = hot.unit[h][2], e = hot.unit[h][3], least = hot.least[h];
            GmVec3 u[4];
#pragma unroll
            for (std::uint32_t k = 0u; k < 4u; ++k) {
                const float x = t.corners[k].x + r0.w, yy = t.corners[k].y + r1.w, z = t.corners[k].z + r2.w;
                const float px = Dot3(x, yy, z, r0.x, r0.y, r0.z) - cx, py = Dot3(x, yy, z, r1.x, r1.y, r1.z) - cy, pz = Dot3(x, yy, z, r2.x, r2.y, r2.z) - cz;
                u[k] = {px * a, fmaf(py, c, pz * d), pz * e};
            }
            const std::uint32_t halves = t.second != NoNode ? 2u : 1u;
            GmVec3 middle = u[1], last = u[2];
#pragma unroll 1
            for (std::uint32_t half = 0u; half < halves; ++half) {
                if (ReachesUnit(u[0], middle, last, PlaneRoom(t) * least, PointRoom(t) * least)) found |= 1u << half;
                middle = u[2]; last = u[3];
            }
        }
        std::uint32_t all = pooled, slot = Places<2u>(__popc(found), all);
        if (all > from + 32u) return false;   // (they are written over the pairs that are done with)
        for (; found != 0u; found &= found - 1u) b.pair[slot++] = static_cast<std::uint16_t>((it.pair & 0x1fffu) | (found & 1u ? 0u : 1u << 13u));
        pooled = all;
        NEAR_ROUND(4, pairs - from < 32u ? pairs - from : 32u); NEAR_ROUND(5, 1);
        return true;
    }

    // 1. A triangle whose box meets the car's: its box in the car's space against the shapes', and its plane against the shapes.
    template <bool Kinds>
    __device__ __forceinline__ bool Second(std::uint32_t from, std::uint32_t hits, std::uint32_t hit, const Record &t, std::uint32_t &pairs) {
        std::uint32_t meets = 0u;
        if (from + lane < hits) {
            const float4 *const p = b.pose[hit >> 12u];
            const float4 r0 = p[0], r1 = p[1], r2 = p[2], w = p[3];
            const float3 c = make_float3(t.corners[0].x + r0.w, t.corners[0].y + r1.w, t.corners[0].z + r2.w);
            const float3 e = make_float3(t.corners[1].x - t.corners[0].x, t.corners[1].y - t.corners[0].y, t.corners[1].z - t.corners[0].z);
            const float3 f = make_float3(t.corners[2].x - t.corners[0].x, t.corners[2].y - t.corners[0].y, t.corners[2].z - t.corners[0].z);
            const float3 j = make_float3(t.corners[3].x - t.corners[0].x, t.corners[3].y - t.corners[0].y, t.corners[3].z - t.corners[0].z);
            const Hot &hot = CarOf<Kinds>(hit >> 12u).hot;
            // The corners in the car's space, and the first triangle's plane there: its normal is the cross product of the turned edges.
            const auto turn = [](const float4 &row, const float3 &by) { return Dot3(by.x, by.y, by.z, row.x, row.y, row.z); };
            const float3 a = make_float3(turn(r0, c), turn(r1, c), turn(r2, c)), g = make_float3(turn(r0, e), turn(r1, e), turn(r2, e)), k = make_float3(turn(r0, f), turn(r1, f), turn(r2, f)), m = make_float3(turn(r0, j), turn(r1, j), turn(r2, j));
#ifdef NEAR_TURNED
            const float3 n = Cross3(g, k);
            const float plane = Dot3(n.x, n.y, n.z, a.x, a.y, a.z);
#else
            const float3 v = Cross3(e, f), n = make_float3(turn(r0, v), turn(r1, v), turn(r2, v));
            const float plane = Dot3(v.x, v.y, v.z, c.x, c.y, c.z);
#endif
            const float slack = PlaneRoom(t) * ((fabsf(n.x) + fabsf(n.y)) + fabsf(n.z)) * 1.0001f;
            // (the room for the box is one for each axis of the world; turned it is the root of 3 times that at the most)
            const float room = 1.75f * BoxRoom(t);
            // Before the plane a point of the triangle itself has to be within reach of the center, and none is farther from the plane than the box's room; only behind it the exact collision asks its own, turned plane.
            const float before = BoxRoom(t) * ((fabsf(n.x) + fabsf(n.y)) + fabsf(n.z)) * 1.0001f;
            const float lowX = fminf(fminf(g.x, k.x), fminf(m.x, 0.0f)) + (a.x - room), lowY = fminf(fminf(g.y, k.y), fminf(m.y, 0.0f)) + (a.y - room), lowZ = fminf(fminf(g.z, k.z), fminf(m.z, 0.0f)) + (a.z - room);
            const float highX = fmaxf(fmaxf(g.x, k.x), fmaxf(m.x, 0.0f)) + (a.x + room), highY = fmaxf(fmaxf(g.y, k.y), fmaxf(m.y, 0.0f)) + (a.y + room), highZ = fmaxf(fmaxf(g.z, k.z), fmaxf(m.z, 0.0f)) + (a.z + room);
            // (a shape's side less the triangle's, byte by byte: the highest bit stays where the triangle does not begin behind the shape. The wheels' lower sides are at 127 less the levels of their upper ones, or below)
            const float (&nx)[4] = hot.levels[0], (&nz)[4] = hot.levels[1], (&ny)[4] = hot.levels[2], (&nw)[4] = hot.levels[3];
            const std::uint32_t x0 = Levels(lowX, nx[0], nx[1]), x1 = Levels(highX, nx[2], nx[3]), z0 = Levels(lowZ, nz[0], nz[1]), z1 = Levels(highZ, nz[2], nz[3]), high = b.heights[hit >> 12u];
            const std::uint32_t ofWheels = (hot.boxes[0] - x0) & (hot.boxes[2] - x1) & (hot.boxes[4] - z0) & (hot.boxes[6] - z1) & (high - Levels(lowY, nw[0], nw[1])) & ((high ^ 0x7f7f7f7fu) - Levels(highY, nw[2], nw[3])) & 0x80808080u;
            const std::uint32_t ofOthers = (hot.boxes[1] - x0) & (hot.boxes[3] - x1) & (hot.boxes[5] - z0) & (hot.boxes[7] - z1) & (hot.tall[0] - Levels(lowY, ny[0], ny[1])) & (hot.tall[1] - Levels(highY, ny[2], ny[3])) & 0x80808080u;
            const float xx = n.x * n.x, yy = n.y * n.y, zz = n.z * n.z, yz = n.y * n.z;
            const float heights[4] = {w.x, w.y, w.z, w.w};
            const float wheels = fmaf(xx, hot.wheel[0], (yy + zz) * hot.wheel[1]);
            // (the signs of the differences, no predicates: there are only seven of those)
            const auto sign = [](float value) { return __float_as_uint(value); };
            std::uint32_t outside = 0u;
#pragma unroll
            for (std::uint32_t h = 8u; h-- > 0u;) {
                // (the center behind the plane, or farther before it than the ellipsoid reaches)
                const float off = fmaf(n.z, hot.z[h], fmaf(n.y, h < 4u ? heights[h & 3u] : hot.y[h], fmaf(n.x, hot.x[h], -plane))), beyond = fmaxf(off - before, 0.0f);
                const float (&s)[4] = hot.support[h & 3u], reach = h < 4u ? wheels : fmaf(yz, s[3], fmaf(zz, s[2], fmaf(yy, s[1], xx * s[0])));
                const std::uint32_t bits = sign(off + slack) | sign(fmaf(-beyond, beyond, reach));
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
                outside = outside << 1u | bits >> 31u;
#else
                outside = __funnelshift_l(bits, outside, 1u);
#endif
            }
            // (a byte's highest bit k to bit 28 + k)
            meets = (ofWheels * 0x204081u >> 28u | ofOthers * 0x204081u >> 28u << 4u) & ~outside;
        }
        NEAR_ROUND(2, 32); NEAR_ROUND(3, 1);
        std::uint32_t all = pairs, slot = Places<4u>(__popc(meets), all);
        if (all > MostPairs) return false;   // (no room: this round comes again when those that there are have gone through the next stages)
        for (; meets != 0u; meets &= meets - 1u) b.pair[slot++] = static_cast<std::uint16_t>((from + lane) << 3u | cd::LowestBit(meets));
        pairs = all;
        return true;
    }

    // A stage's rounds, from 'from' on. What a round reads from global memory is asked for a round before, and which it is two rounds before: the threads go on while it comes. Where it stopped: 'round' says false there.
    template <class At, class Load, class Do> __device__ __forceinline__ std::uint32_t Rounds(std::uint32_t from, std::uint32_t count, At &&which, Load &&load, Do &&round) const {
        if (from >= count) return from;
        const std::uint32_t one = from;
        const auto at = [&](std::uint32_t i) { return which(i < count ? i : one); };
        auto now = at(from + lane), next = at(from + lane + 32u);
        auto have = load(now);
#pragma unroll 1
        for (; from < count; from += 32u) {
            const auto after = at(from + lane + 64u);
            const auto comes = load(next);
            if (!round(from, now, have)) break;
            now = next; next = after; have = comes;
        }
        return from;
    }
    // A hit, lane * 4096 + record; and a pair with its hit.
    std::uint32_t half = 0u;  // the first hit of the lanes from 16 on
    __device__ __forceinline__ std::uint32_t Hit(std::uint32_t i) const { return b.hit[i] | (i >= half ? 1u << 16u : 0u); }
    __device__ __forceinline__ Asked Pair(std::uint32_t i) const { const std::uint32_t pair = b.pair[i]; return {pair, Hit(pair >> 3u & 1023u)}; }

    // Room for what every thread has (less than 1 << Bits each): where its own begins; 'count' goes on by all of it.
    template <std::uint32_t Bits> __device__ __forceinline__ std::uint32_t Places(std::uint32_t mine, std::uint32_t &count) const {
        std::uint32_t slot = count;
#pragma unroll
        for (std::uint32_t k = 0u; k < Bits; ++k) {
            const std::uint32_t with = __ballot_sync(0xffffffffu, (mine >> k & 1u) != 0u);
            slot += static_cast<std::uint32_t>(__popc(with & before)) << k;
            count += static_cast<std::uint32_t>(__popc(with)) << k;
        }
        return slot;
    }

    // Which boxes of 32 of a list meet its car's: a thread each part, whichever car's.
    __device__ __forceinline__ std::uint32_t Part(std::uint32_t part, std::uint32_t &at) const {
        std::uint32_t whose = 0u, mask = 0u;  // the last car whose first part is not behind it (of cars without any the one after them)
#pragma unroll
        for (std::uint32_t k = 16u; k != 0u; k >>= 1u) if (b.range[whose + k] >> 16u <= part) whose += k;
        const Box its = b.its[whose];
        const std::uint32_t range = b.range[whose];
        const std::uint32_t skip = (part - (range >> 16u)) << 5u, left = (range & 0xffffu) - skip, first = b.first[whose] + skip;
        // (eight at a time, the last first; the next eight are asked for before these are looked at)
        struct Eight { uint4 two[4]; };
        const auto load = [&](std::uint32_t k) { return ReadBack(reinterpret_cast<const Eight *>(back->box + first) + k); };
        Eight now = load(3u);
#pragma unroll 1
        for (std::uint32_t k = 4u; k-- > 0u;) {
            const Eight next = load(k == 0u ? 0u : k - 1u);
            mask <<= 8u;
#pragma unroll
            for (std::uint32_t i = 0u; i < 4u; ++i) {
                const uint4 two = now.two[i];
                mask |= ((((two.y - its.least) & (its.most - two.x) & AboveSteps) == AboveSteps ? 1u : 0u) | (((two.w - its.least) & (its.most - two.z) & AboveSteps) == AboveSteps ? 2u : 0u)) << (2u * i);
            }
            now = next;
        }
        if (left < 32u) mask &= (1u << left) - 1u;
        at = whose << 12u | first;
        return mask;
    }

    // The map table (maptable.md): the cells of the wheels' centers and of the car's middle. False: this car goes the other way in this substep.
    struct Cells { std::uint32_t wheel[4], body; };
    __device__ __forceinline__ bool LookUp(const MapTable &m, const GmIso4 &pose, const float (&wheelY)[4], bool turn, Cells &cells) const {
        const GmMat3 &r = pose.rotation; const GmVec3 &t = pose.translation;
        std::uint32_t block[5], in[5], place[5];
#pragma unroll
        for (std::uint32_t h = 0u; h < 5u; ++h) {
            const float cx = h < 4u ? car.hot.x[h & 3u] : m.middle[0], cy = h < 4u ? wheelY[h & 3u] : m.middle[1], cz = h < 4u ? car.hot.z[h & 3u] : m.middle[2];
            const float per = static_cast<float>(1u << (h < 4u ? WheelBits : BodyBits)) / BlockSize;
            const auto axis = [&](float x, float y, float z, float at, float origin, std::uint32_t size) {   // (what is outside, or no number, falls into a block at the rim, which is never filled)
                const float g = (fmaf(cz, z, fmaf(cy, y, fmaf(cx, x, at))) - origin) * per;
                const std::uint32_t c = static_cast<std::uint32_t>(fmaxf(g, 0.0f)), most = (size << (h < 4u ? WheelBits : BodyBits)) - 1u;
                return c < most ? c : most;
            };
            const std::uint32_t x = axis(r.basisX.x, r.basisY.x, r.basisZ.x, t.x, m.origin[0], m.size[0]), y = axis(r.basisX.y, r.basisY.y, r.basisZ.y, t.y, m.origin[1], m.size[1]), z = axis(r.basisX.z, r.basisY.z, r.basisZ.z, t.z, m.origin[2], m.size[2]);
            const std::uint32_t bits = h < 4u ? WheelBits : BodyBits, low = (1u << bits) - 1u;
            place[h] = (x >> bits) + m.size[0] * ((y >> bits) + m.size[1] * (z >> bits));
            in[h] = (x & low) | (y & low) << bits | (z & low) << 2u * bits;
            block[h] = m.bricks[place[h]];
        }
        std::uint32_t most = 0u, missing = 0u;
#pragma unroll
        for (std::uint32_t h = 0u; h < 5u; ++h) {
            const std::uint32_t word = h < 4u ? m.wheelCells[block[h] * WheelCells + in[h]] : m.bodyCells[block[h] * BodyCells + in[h]];
            if (h < 4u) cells.wheel[h & 3u] = word; else cells.body = word;
            most = word > most ? word : most; missing |= (block[h] == 0u ? 1u : 0u) << h;
        }
        if (turn && missing != 0u) for (std::uint32_t h = 0u; h < 5u; ++h) if ((missing >> h & 1u) != 0u && atomicCAS(m.bricks + place[h], 0u, 1u) == 0u) {   // (seldom)
            const std::uint32_t slot = atomicAdd(m.wanted, 1u);
            if (slot < WantedMost) m.wanted[1u + slot] = place[h];
        }
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
        if (turn) ++(most < TooMany << 24u ? byTable : byLists);
#endif
        return most < TooMany << 24u;
    }
    // The table's way. Its pools in shared memory, words of 32 bits: the pairs (a piece * 2 | whether it has two triangles, the shape << 24, the car << 27), the triangles for the exact test (the place in 'named', shape and car as before), and the fours
    // of the body's lists (which four, the car << 27).
    static constexpr std::uint32_t MostAsked = (sizeof(b.pair) + sizeof(b.hit)) / 4u, MostSifted = 256u, MostSure = 192u, MostFours = MostAsked - MostSifted - MostSure;
    __device__ __forceinline__ void RunTable(const MapTable &m, const GmIso4 &pose, bool turn, const Cells &cells) {
        std::uint32_t *const asked = reinterpret_cast<std::uint32_t *>(b.pair), *const sure = asked + MostSifted, *const fours = sure + MostSure;
        const Hot &hot = car.hot;
        // What a thread still has to put into the pools.
        std::uint32_t body = turn ? cells.body & 0xffffffu : 0u, bodyLeft = turn ? cells.body >> 24u : 0u, wheel = 0u, at = 0u, waits = turn ? (cells.wheel[0] >> 24u) + (cells.wheel[1] >> 24u) + (cells.wheel[2] >> 24u) + (cells.wheel[3] >> 24u) : 0u;
        // Room for as much of it as there is: how many of this thread's, from where on.
        const auto share = [&](std::uint32_t mine, std::uint32_t &all, std::uint32_t most, std::uint32_t &slot) {
            mine = mine < 255u ? mine : 255u;
            slot = Places<8u>(mine, all);
            if (all > most) all = most;
            const std::uint32_t left = slot < most ? most - slot : 0u;
            return mine < left ? mine : left;
        };
        struct Four { uint4 entry; float4 of[4]; };
        std::uint32_t four = 0u, allFours = 0u, sift = 0u, allSifted = 0u, tests = 0u, doneFours = 0u, doneSifted = 0u;
        const std::uint32_t me = 1u << lane;
        // Words for a pool, in the threads' order. False: there is no room for all; those from the front that fit are in it, and 'done' says whose, till the round has come again.
        const auto put = [&](std::uint32_t its, std::uint32_t &pooled, std::uint32_t most, std::uint32_t &done, const auto &write) {
            std::uint32_t with = pooled, to = Places<6u>(its, with);
            if (with <= most) { write(to); pooled = with; done = 0u; return true; }
            const bool fits = to + its <= most;
            if (fits) write(to);
            const std::uint32_t front = __ballot_sync(0xffffffffu, fits), end = __shfl_sync(0xffffffffu, to + its, front == 0u ? 0u : __popc(front) - 1);
            if (front != 0u) pooled = end;
            done |= front;
            return false;
        };
        for (;;) {   // (nearly always once)
            if (sift >= allSifted) {
                sift = allSifted = 0u;
                if (four >= allFours) {
                    std::uint32_t slot;
                    four = allFours = 0u;
                    const std::uint32_t mine = share(bodyLeft, allFours, MostFours, slot);
                    for (std::uint32_t k = 0u; k < mine; ++k) fours[slot + k] = body + k | lane << 27u;
                    body += mine; bodyLeft -= mine;
                    __syncthreads();
                }
                // 1. The body: four pieces of its cell's list, whichever car's: which of its shapes reach their planes.
                four = Rounds(four, allFours, [&](std::uint32_t i) { return fours[i]; },
                    [&](std::uint32_t it) { const float4 *const p = reinterpret_cast<const float4 *>(m.planes) + 4u * (it & 0xffffffu); return Four{*(reinterpret_cast<const uint4 *>(m.lists) + (it & 0xffffffu)), {p[0], p[1], p[2], p[3]}}; },
                    [&](std::uint32_t from, std::uint32_t word, const Four &it) {
                        std::uint32_t found = 0u;
                        if (from + lane < allFours && (doneFours & me) == 0u) {
                            const std::uint32_t whose = word >> 27u;
                            const float4 *const p4 = b.pose[whose];
                            const float4 r0 = p4[0], r1 = p4[1], r2 = p4[2]; const auto &t = b.place[whose]; const float tx = t.x, ty = t.y, tz = t.z;
#pragma unroll
                            for (std::uint32_t i = 0u; i < 4u; ++i) {
                                const float4 p = it.of[i];
                                const float nx = Dot3(p.x, p.y, p.z, r0.x, r0.y, r0.z), ny = Dot3(p.x, p.y, p.z, r1.x, r1.y, r1.z), nz = Dot3(p.x, p.y, p.z, r2.x, r2.y, r2.z), before = Dot3(p.x, p.y, p.z, tx, ty, tz) - p.w;
                                const float xx = nx * nx, yy = ny * ny, zz = nz * nz, yz = ny * nz;
#pragma unroll
                                for (std::uint32_t k = 0u; k < 4u; ++k) {
                                    const float (&s)[4] = hot.support[k];
                                    const float off = fmaf(nz, hot.z[4u + k], fmaf(ny, hot.y[4u + k], fmaf(nx, hot.x[4u + k], before))), beyond = fmaxf(off - BodyRoom, 0.0f), reach = fmaf(yz, s[3], fmaf(zz, s[2], fmaf(yy, s[1], xx * s[0])));
                                    const std::uint32_t out = __float_as_uint(off + BodyRoom) | __float_as_uint(fmaf(-beyond, beyond, reach));   // (the signs: the center behind the plane, or farther before it than the shape reaches)
                                    found |= (~out >> 31u) << (4u * i + k);
                                }
                            }
                        }
                        NEAR_TABLE(0, from + lane < allFours && (doneFours & me) == 0u); NEAR_TABLE(1, __popc(found)); if (lane == 0u) NEAR_TABLE(4, 1);
                        return put(__popc(found), allSifted, MostSifted, doneFours, [&](std::uint32_t to) {
                            for (; found != 0u; found &= found - 1u) {
                                const std::uint32_t bit = cd::LowestBit(found), entry = bit < 8u ? (bit < 4u ? it.entry.x : it.entry.y) : (bit < 12u ? it.entry.z : it.entry.w);
                                asked[to++] = entry | (4u + (bit & 3u)) << 24u | (word & 0xf8000000u);
                            }
                        });
                    });
                if (four >= allFours) {   // the wheels: every piece that their cells name
                    std::uint32_t slot, mine = share(waits, allSifted, MostSifted, slot);
                    waits -= mine;
                    while (mine != 0u) {
                        const std::uint32_t word = cells.wheel[wheel & 3u];
                        if (at < word >> 24u) { asked[slot++] = m.lists[(word & 0xffffffu) + at] | wheel << 24u | lane << 27u; ++at; --mine; } else { ++wheel; at = 0u; }
                    }
                }
                __syncthreads();
            }
            // 2. A shape and a piece. Where the ellipsoid cuts the piece's plane there is an ellipse, and what they touch in is in it: it is in a ball around the ellipse's middle, which has to reach the piece's box and one of its triangles.
            sift = Rounds(sift, allSifted, [&](std::uint32_t i) { return asked[i]; }, [&](std::uint32_t it) { return cd::ReadScene(m.pieces + (it >> 1u & 0x7fffffu)); },
                [&](std::uint32_t from, std::uint32_t it, const FlatPiece &p) {
                    std::uint32_t found = 0u;
                    if (from + lane < allSifted && (doneSifted & me) == 0u) {
                        const std::uint32_t whose = it >> 27u, h = it >> 24u & 7u;
                        const float4 *const p4 = b.pose[whose];
                        const float4 r0 = p4[0], r1 = p4[1], r2 = p4[2]; const auto &t = b.place[whose]; const float tx = t.x, ty = t.y, tz = t.z;
                        const float cx = hot.x[h], cy = h < 4u ? reinterpret_cast<const float *>(p4 + 3)[h] : hot.y[h], cz = hot.z[h], widest = hot.widest[h];
                        const float (&s)[4] = hot.sieve[h];
                        const float nx = Dot3(p.plane[0], p.plane[1], p.plane[2], r0.x, r0.y, r0.z), ny = Dot3(p.plane[0], p.plane[1], p.plane[2], r1.x, r1.y, r1.z), nz = Dot3(p.plane[0], p.plane[1], p.plane[2], r2.x, r2.y, r2.z);
                        const float off = fmaf(nz, cz, fmaf(ny, cy, fmaf(nx, cx, Dot3(p.plane[0], p.plane[1], p.plane[2], tx, ty, tz) - p.plane[3])));
                        const float twist = 0.5f * s[3], sx = s[0] * nx, sy = fmaf(s[1], ny, twist * nz), sz = fmaf(s[2], nz, twist * ny);
                        const float per = 1.0f / (fmaf(sz, nz, fmaf(sy, ny, sx * nx)) + 1.0e-30f), by = off * per;   // (no plane is known: n is 0, and so is by)
                        const float beyond = fmaxf(fabsf(off) - BodyRoom, 0.0f), left = 1.001f - beyond * beyond * per, loose = widest * BodyRoom * sqrtf(per);
                        const float ex = fmaf(-sx, by, cx), ey = fmaf(-sy, by, cy), ez = fmaf(-sz, by, cz);
                        // (how far the ellipse reaches from its middle along a direction of the car's space, and whether that is as far as 'far')
                        const auto reaches = [&](float x, float y, float z, float far) {
                            const float along = fmaf(z, sz, fmaf(y, sy, x * sx)), wide = fmaf(-along * along, per, fmaf(y * z, s[3], fmaf(z * z, s[2], fmaf(y * y, s[1], x * x * s[0])))), least = fmaxf(far - loose, 0.0f);
                            return least * least <= fmaf(wide, left, 1.0e-6f);
                        };
                        const auto half = [&](std::uint32_t axis) { const std::uint32_t v = p.half >> 10u * axis & 1023u; return v == 1023u ? 1.0e9f : static_cast<float>(v) * 0.0625f; };
                        const float x = fmaf(ez, r2.x, fmaf(ey, r1.x, fmaf(ex, r0.x, tx))), y = fmaf(ez, r2.y, fmaf(ey, r1.y, fmaf(ex, r0.y, ty))), z = fmaf(ez, r2.z, fmaf(ey, r1.z, fmaf(ex, r0.z, tz)));
                        const bool near = (off > -BodyRoom) & (left > 0.0f) & reaches(r0.x, r1.x, r2.x, fabsf(x - p.middle[0]) - half(0u)) & reaches(r0.y, r1.y, r2.y, fabsf(y - p.middle[1]) - half(1u)) & reaches(r0.z, r1.z, r2.z, fabsf(z - p.middle[2]) - half(2u));
                        const float side = Dot3(x, y, z, p.side[0], p.side[1], p.side[2]) - p.side[3];
                        const bool both = reaches(Dot3(p.side[0], p.side[1], p.side[2], r0.x, r0.y, r0.z), Dot3(p.side[0], p.side[1], p.side[2], r1.x, r1.y, r1.z), Dot3(p.side[0], p.side[1], p.side[2], r2.x, r2.y, r2.z), fabsf(side) - BodyRoom);
                        found = (near & ((side < 0.0f) | both) ? 1u : 0u) | (near & ((side >= 0.0f) | both) ? (it & 1u) << 1u : 0u);
                    }
                    if (lane == 0u) NEAR_TABLE(6, 1); NEAR_TABLE(5, from + lane < allSifted && (doneSifted & me) == 0u);
                    return put(__popc(found), tests, MostSure, doneSifted, [&](std::uint32_t to) {
                        const std::uint32_t name = it & ~1u;
                        if ((found & 1u) != 0u) sure[to++] = name;
                        if ((found & 2u) != 0u) sure[to] = name + 1u;
                    });
                });
            const bool full = sift < allSifted, more = full || four < allFours || __any_sync(0xffffffffu, (bodyLeft | waits) != 0u);
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
            if (lane == 0u && (full || !more)) { gTab[2] += tests; gTab[3] += (tests + 31) / 32; }
#endif
            if (full || !more) {
                __syncthreads();
                std::uint32_t strange = 0u;
                Rounds(0u, tests, [&](std::uint32_t k) { return sure[k]; }, [&](std::uint32_t it) { return cd::ReadScene(m.faces + (it & 0xffffffu)); },
                       [&](std::uint32_t from, std::uint32_t it, const MapFace &face) { NEAR_COUNT(3); ExactFace(from, tests, it, face, sure, strange); return true; });
                if (strange != 0u) {   // (cars that have not turned yet, and what stands askew)
                    __syncthreads();
                    std::uint32_t its = touches; bool fits = room;
                    ExactOthers(packed, car, parts, b, back, sure, strange, its, fits);
                    touches = its; room = fits;
                }
                tests = 0u;
                __syncthreads();
            }
            if (!more) break;
        }
        __syncthreads();
    }

    // The whole of it. The lists are looked through in parts of 32 boxes, whichever car's: a thread with a short list takes over parts of a long one.
    template <bool Kinds = false>
    __device__ __forceinline__ void Run(const Mine &mine, bool turn, const GmIso4 &, const float (&)[4], const GmVec3 &lower, const GmVec3 &upper) {
        const auto steps = [](float low, float high) { return BoxSteps * quick::Inverse(high - low); };
        const GmVec3 scale = {steps(mine.lower.x, mine.upper.x), steps(mine.lower.y, mine.upper.y), steps(mine.lower.z, mine.upper.z)};
        const std::uint32_t least = Down((lower.x - mine.lower.x) * scale.x) | Down((lower.y - mine.lower.y) * scale.y) << 10u | Down((lower.z - mine.lower.z) * scale.z) << 20u;
        const std::uint32_t most = Up((upper.x - mine.lower.x) * scale.x) | Up((upper.y - mine.lower.y) * scale.y) << 10u | Up((upper.z - mine.lower.z) * scale.z) << 20u | AboveSteps;
        const std::uint32_t length = turn && mine.count != NoList ? mine.count : 0u;
        std::uint32_t parts = (length + 31u) >> 5u, upTo = parts;  // of all threads up to this one
#pragma unroll
        for (std::uint32_t k = 1u; k < 32u; k <<= 1u) { const std::uint32_t other = __shfl_up_sync(0xffffffffu, upTo, k); if (lane >= k) upTo += other; }
        b.its[lane] = {least, most};
        b.first[lane] = mine.first;
        b.range[lane] = (upTo - parts) << 16u | length;
        parts = __shfl_sync(0xffffffffu, upTo, 31u);
        NEAR_ROUND(0, 1); NEAR_ROUND(1, parts);
        // Every stage does all its rounds before the next one begins: each is a short loop then, which the instruction caches nearest to the threads hold.
        std::uint32_t next = 0u;
        do {
            std::uint32_t hits = 0u;
            half = MostHits;
            NEAR_CLOCK(0);
            __syncthreads();
            for (std::uint32_t taken = 32u; next < parts && taken == 32u; next += taken) {
                std::uint32_t mask = 0u, at = 0u, all = hits;
                if (next + lane < parts) mask = Part(next + lane, at);
                const std::uint32_t mine = __popc(mask);
                std::uint32_t slot = Places<6u>(mine, all);
                const std::uint32_t high = __ballot_sync(0xffffffffu, mask != 0u && at >> 16u != 0u);
                if (half == MostHits && high != 0u) half = __shfl_sync(0xffffffffu, slot, cd::LowestBit(high));
                // (as many of the threads' as there is room for, from the first on)
                if (all > MostHits) {
                    const bool fits = slot + mine <= MostHits;
                    taken = __popc(__ballot_sync(0xffffffffu, fits));
                    all = __shfl_sync(0xffffffffu, slot, taken);
                    if (!fits) mask = 0u;
                }
                hits = all;
                for (; mask != 0u; mask &= mask - 1u) b.hit[slot++] = static_cast<std::uint16_t>(at + cd::LowestBit(mask));
                NEAR_ROUND(15, 1);
            }
            const bool rests = next < parts;   // (rare: the lists go on when these hits are done)
            if (rests) { __syncthreads(); back->aside[0][lane] = b.its[lane].least; back->aside[1][lane] = b.its[lane].most; back->aside[2][lane] = b.range[lane]; back->aside[3][lane] = b.first[lane]; }
            NEAR_CLOCK(10);
            const auto record = [&](std::uint32_t hit) { return ReadBack(back->record + (hit & 4095u)); };
            std::uint32_t from = 0u;
            do {
                std::uint32_t pairs = 32u, third = 32u;   // (the first 32 places are for what the third stage finds)
                __syncthreads();
                from = Rounds(from, hits, [&](std::uint32_t i) { return Hit(i); }, record, [&](std::uint32_t at, std::uint32_t hit, const Record &t) { NEAR_COUNT(6); return Second<Kinds>(at, hits, hit, t, pairs); });
                NEAR_CLOCK(15);
                do {
                    std::uint32_t pooled = 0u;
                    __syncthreads();
                    third = Rounds(third, pairs, [&](std::uint32_t i) { return Pair(i); }, [&](const Asked &it) { return record(it.hit); }, [&](std::uint32_t at, const Asked &it, const Record &t) { NEAR_COUNT(5); return Third<Kinds>(at, pairs, it, t, pooled); });
                    NEAR_CLOCK(12);
                    __syncthreads();
                    Rounds(0u, pooled, [&](std::uint32_t i) { return Pair(i); }, [&](const Asked &it) { return *reinterpret_cast<const Place *>(&back->record[it.hit & 4095u].rooms); }, [&](std::uint32_t at, const Asked &it, const Place &where) { NEAR_COUNT(3); Exact<Kinds>(at, pooled, it, where); return true; });
                } while (third < pairs);
            } while (from < hits);
            if (rests) { __syncthreads(); b.its[lane] = {back->aside[0][lane], back->aside[1][lane]}; b.range[lane] = back->aside[2][lane]; b.first[lane] = back->aside[3][lane]; }
        } while (next < parts);
        __syncthreads();
    }
};

// The general exact test for what RunTable has left in the front of its pool. Out of line: seldom anything is.
__device__ __noinline__ static void ExactOthers(const CudaPackedSceneHeader *packed, const Car &car, const Scene &parts, Block &b, Back *back, const std::uint32_t *pool, std::uint32_t count, std::uint32_t &touches, bool &room) {
    Search search{packed, car, parts, b, back, threadIdx.x, (1u << threadIdx.x) - 1u, touches};
    const Named *const named = parts.map.named;
    search.Rounds(0u, count, [&](std::uint32_t k) { return pool[k]; }, [&](std::uint32_t it) { return ReadNamed(named + (it & 0xffffffu)); },
                  [&](std::uint32_t from, std::uint32_t it, const Named &its) { NEAR_COUNT(4); search.template Exact<false>(from, count, it >> 27u, it >> 24u & 7u, its); return true; });
    touches = search.touches; room = room && search.room;
}
// The way through the lists, for the cars of a warp that the table does not know (their number is seldom above 0): out of line.
__device__ __noinline__ static void RunLists(const CudaPackedSceneHeader *packed, const Car &car, const Scene &parts, Block &b, Back *back, const Mine &mine, bool turn, const GmIso4 &pose, const float (&wheelY)[4], const GmVec3 &lower, const GmVec3 &upper, std::uint32_t &touches, bool &room) {
    Search search{packed, car, parts, b, back, threadIdx.x, (1u << threadIdx.x) - 1u, touches};
    search.Publish(mine, pose, wheelY);
    __syncthreads();
    search.Run(mine, turn, pose, wheelY, lower, upper);
    touches = search.touches; room = search.room;
}
// The same where the cars differ in their shapes. (Out of line: the usual way does not pay for it.)
template <typename = void>
__device__ __noinline__ bool RunKinds(const CudaPackedSceneHeader *packed, const Car &car, const Kind *kinds, const Scene parts, Block &b, Back *back, std::uint32_t lane, std::uint32_t kind, const Mine &mine, bool turn, const GmIso4 &pose, const float (&wheelY)[4], const GmVec3 &lower, const GmVec3 &upper) {
    Search search{packed, car, parts, b, back, lane, (1u << lane) - 1u};
    search.kinds = kinds;
    search.Publish(mine, pose, wheelY, kind);
    __syncthreads();
    search.template Run<true>(mine, turn, pose, wheelY, lower, upper);
    return search.room;
}
template <typename = void>
__device__ __noinline__ void KindBox(const Kind &kind, const GmIso4 &pose, const float (&wheelY)[4], GmVec3 &lower, GmVec3 &upper) { CarBox(kind.car, pose, wheelY, lower, upper); }

// Whether the left of two contacts of a car comes before the right one, where their first values are the same: 1 or 0; 2: nobody knows without the present way.
__device__ __noinline__ static std::uint32_t Before(const Touch *left, const Touch *right) {
    const float l[9] = {left->point.x, left->point.y, left->point.z, left->normal.x, left->normal.y, left->normal.z, left->separation.x, left->separation.y, left->separation.z};
    const float r[9] = {right->point.x, right->point.y, right->point.z, right->normal.x, right->normal.y, right->normal.z, right->separation.x, right->separation.y, right->separation.z};
    for (std::uint32_t k = 0u; k < 9u; ++k) if (l[k] != r[k]) return l[k] > r[k] ? 1u : 0u;
    // The same in all: as they were found (MergeShapeContacts: a face's own first, then the walk through the scene).
    if (((left->what ^ right->what) >> 9u & 7u) != 0u) return 2u;
    if (((left->what ^ right->what) >> 8u & 1u) != 0u) return left->what >> 8u & 1u;
    return left->record < right->record ? 1u : 0u;
}

// A car's contacts for the answer to them, in the present way's order. count: NoList if they have to be found in the present way.
struct Touches {
    Block *b;
    const Back *back;
    const Car *car;
    std::uint32_t collisionCount = 0u;
    col::OverflowReason overflowReason = col::OverflowReason::None;
    forevervalidator::simulation::cuda::race::CoreTriggers *triggers = nullptr;
    struct One { GmVec3 separation, impulseNormal, contactPoint; std::uint32_t materialA, materialB, movingShapeIndex, staticSurfaceIndex, staticActorIndex; };
    __device__ __forceinline__ const Touch *Place(std::uint32_t index) const { return back->touch + (index < ContactsInShared ? b->touch[index][threadIdx.x] : back->order[index][threadIdx.x]); }
    __device__ __forceinline__ One Ordered(std::uint32_t index) const {
        const Touch t = ReadBack(Place(index));
        const std::uint32_t s = t.what >> 9u & 7u;
        return {t.separation, t.normal, t.point, car->shape[s].material, t.what & 0xffu, s, t.surface, t.actor};
    }
};

}  // namespace nearlist
