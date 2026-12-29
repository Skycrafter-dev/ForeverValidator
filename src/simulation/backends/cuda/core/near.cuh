// The sieve of the search core: which triangles may touch which shapes of the car. A warp's cars share their lists of near triangles, which are
// in shared memory; all 32 threads make them together. Needs every thread of the block (one warp) at the same place, finished cars too.
#pragma once
#include "simulation/backends/cuda/cuda_collision.cuh"
#include "simulation/backends/cuda/cuda_collision_response.cuh"
#include "simulation/backends/cuda/core/near_scene.h"
namespace nearlist {
namespace col = forevervalidator::simulation::cuda::collision;
namespace cx = forevervalidator::simulation::cuda::exact;
namespace cd = forevervalidator::simulation::cuda::collision::detail;
#ifndef NEAR_SITE
#define NEAR_SITE 4.0f  // cars so near each other (meters, each axis) share a list
#endif
#ifndef NEAR_AHEAD
#define NEAR_AHEAD 6.0f  // ticks that a list is meant to last
#endif
#ifndef NEAR_STACK
#define NEAR_STACK 384
#endif
#ifndef NEAR_BOXES
#define NEAR_BOXES 256
#endif
#ifdef NEAR_ROUNDS  // (the processor's stand-in counts rounds)
inline long long rounds[16];
#define NEAR_ROUND(n, v) (threadIdx.x == 0u ? void(rounds[n] += (v)) : void())
#else
#define NEAR_ROUND(n, v)
#endif
constexpr std::uint32_t BoxesInShared = NEAR_BOXES, MostRecords = 2048u, StackItems = NEAR_STACK, MostSorted = 2u * StackItems, NoList = 0xffffffffu;
constexpr std::uint32_t ItemCapacity = 512u, PairCapacity = 512u, PoolCapacity = 256u;
constexpr std::uint32_t MostContacts = 4096u, ContactsOfCar = 128u, ContactsInShared = 16u;  // of a warp, of a car
// A contact, in the world. what: the other side's material, 1 << 8 a face's own, the shape << 9, 1 << 12 a trigger's.
struct alignas(16) Touch { GmVec3 normal, point, separation, face; std::uint32_t what, surface, actor, record; };
static_assert(sizeof(Touch) == 64u);
// What the exact test wants of a surface besides its place.
struct alignas(16) Ground { std::uint32_t firstMaterial, materialCount, order, unused; };
// A triangle of a list, in global memory: the corners from the center of its region.
struct alignas(16) Record { GmVec3 corners[3]; float room; std::uint32_t cell, surface; };
static_assert(sizeof(Record) == 48u);
// What a warp has in global memory.
struct Back {
    Record record[MostRecords];
    std::uint32_t hit[2][MostRecords], sorted[2][MostRecords];
    std::uint32_t box[2][MostRecords];  // those that have no room in shared memory
    std::uint32_t keys[MostRecords];
    Touch touch[MostContacts];
    // The cars' contacts: the first value, and the place * 16 + the shape * 2 + a face's own; after ordering the place alone.
    struct Tag { float first; std::uint32_t what; } tag[ContactsOfCar][32];
    std::uint32_t order[ContactsOfCar][32];  // what has no room in Block::touch
};
// Back is written in the same launch: plain loads, not the __ldg of the scene.
template <typename T> __device__ __forceinline__ T ReadBack(const T *from) {
    static_assert(sizeof(T) % 16u == 0u);
    uint4 w[sizeof(T) / 16u];
#pragma unroll
    for (std::uint32_t k = 0u; k < sizeof(T) / 16u; ++k) w[k] = reinterpret_cast<const uint4 *>(from)[k];
    T to;
    __builtin_memcpy(&to, w, sizeof to);
    return to;
}
constexpr std::uint32_t BackWords = sizeof(Back) / 4u;
// What a warp has in shared memory. The parts of a union are never in use together.
struct Block {
    union {
        std::uint32_t stack[2][StackItems];
        std::uint32_t keys[MostSorted];
        struct { std::uint16_t item[ItemCapacity], pair[PairCapacity]; std::uint32_t pool[PoolCapacity]; };  // lane * 2048 + record; item * 8 + shape; Pooled
        struct { float first[ContactsInShared][32]; std::uint16_t touch[ContactsInShared][32]; };  // Back::tag, from the ordering to the end of the substep
    };
    std::uint32_t box[2][BoxesInShared];  // a triangle's box in steps of the region: least and most, 7 bits an axis
    union {
        float4 pose[32][4];  // the cars: the rotation's rows and where the region's center is from the car; the wheels' heights
        struct { float site[6][32]; std::uint32_t count[32], start[32], next[32]; };  // while lists are made: the regions, the lists' lengths and where they are
    };
    float4 place[32];
    std::uint32_t touches[32];  // how many contacts the cars have
    std::uint32_t top, hits, failed;
};
// What a car keeps of it from tick to tick.
struct Mine {
    GmVec3 lower{1.0f, 1.0f, 1.0f}, upper{-1.0f, -1.0f, -1.0f};  // the region that the list is good for
    std::uint32_t first = 0u, count = NoList;
};
__device__ __forceinline__ std::uint32_t BoxAt(const Block &b, const Back *back, std::uint32_t side, std::uint32_t at) {
    if (at < BoxesInShared) return b.box[side][at];
    return back->box[side][at];
}
// Places in a region, in steps: a box's lower side and its upper one, never too tight.
constexpr float BoxSteps = 125.0f;
__device__ __forceinline__ std::uint32_t Down(float steps) { return static_cast<std::uint32_t>(fminf(fmaxf(steps - 0.02f, 0.0f), 127.0f)); }
__device__ __forceinline__ std::uint32_t Up(float steps) { return static_cast<std::uint32_t>(fminf(fmaxf(steps + 1.02f, 0.0f), 127.0f)); }
__device__ __forceinline__ float WheelAt(const float (&y)[4], std::uint32_t w) { return w < 2u ? (w == 0u ? y[0] : y[1]) : (w == 2u ? y[2] : y[3]); }

// The car's box in the world.
__device__ __forceinline__ void CarBox(const Car &car, const GmIso4 &pose, const float (&wheelY)[4], GmVec3 &lower, GmVec3 &upper) {
    const float least = fminf(fminf(wheelY[0], wheelY[1]), fminf(wheelY[2], wheelY[3])) - car.wheelHalf, most = fmaxf(fmaxf(wheelY[0], wheelY[1]), fmaxf(wheelY[2], wheelY[3])) + car.wheelHalf;
    const float low = fminf(car.low[1], least), high = fmaxf(car.high[1], most);
    const GmBoxAligned box = cd::TransformBox({{0.5f * (car.low[0] + car.high[0]), 0.5f * (low + high), 0.5f * (car.low[2] + car.high[2])},
                                               {0.5f * (car.high[0] - car.low[0]) + 0.002f, 0.5f * (high - low) + 0.002f, 0.5f * (car.high[2] - car.low[2]) + 0.002f}}, pose);
    lower = cd::Subtract(box.center, box.halfExtents);
    upper = cd::Add(box.center, box.halfExtents);
}

// (PlaceNearTriangle of the present list, without its plane) False: no shape in the region can touch it.
__device__ __forceinline__ bool PlaceTriangle(const CudaSceneMeshLeaf &leaf, const GmIso4 &toWorld, const GmBoxAligned &region, float reach, float flatness, GmVec3 (&corners)[3], float &room) {
    constexpr float Epsilon = 1.1920928955078125e-7f;
    const GmVec3 edge01 = cd::TransformDirection(toWorld.rotation, cd::Subtract(leaf.vertices[1], leaf.vertices[0]));
    const GmVec3 edge02 = cd::TransformDirection(toWorld.rotation, cd::Subtract(leaf.vertices[2], leaf.vertices[0]));
    const GmVec3 cross = cd::Cross(edge01, edge02);
    const auto length = [](const GmVec3 &v) { return sqrtf(cd::Dot(v, v)); };
    const auto size = [](const GmVec3 &v) { return (fabsf(v.x) + fabsf(v.y)) + fabsf(v.z); };
    const float crossLength = length(cross);
    const GmVec3 start = cd::Subtract(cd::TransformPoint(toWorld, leaf.vertices[0]), region.center);
    corners[0] = start; corners[1] = cd::Add(start, edge01); corners[2] = cd::Add(start, edge02);
    const float far = length(start) + length(region.halfExtents);
    const float common = 4.0f * Epsilon * (1.0f + size(region.center) + size(region.halfExtents) + 3.0f * size(toWorld.translation));
    const float corner = 7.0f * Epsilon * (2.0f * fmaxf(fmaxf(size(leaf.vertices[0]), size(leaf.vertices[1])), size(leaf.vertices[2])) + far);
    const float length01 = length(edge01), length02 = length(edge02), sides = 2.0f * (length01 + length02);
    const float tilt = 4.0f * Epsilon * flatness * length01 * length02;
    room = cd::NearNoRoom;
    if (!(crossLength > 1.0e-12f)) return true;
    const float perLength = 1.0f / crossLength;
    const float own = 5.0e-5f * reach + 2.0e-6f * far + corner * (3.0f + 2.0f * reach * sides * perLength) + tilt * far * perLength;
    room = common + 2.0f * own + 0.001f;
    if (!(common + own < 0.9f * cd::NearPlaneRoundings)) return true;
    const GmVec3 direction = cd::Scale(cross, perLength);
    const float distance = cd::Dot(direction, start);
    const float across = (fabsf(direction.x) * region.halfExtents.x + fabsf(direction.y) * region.halfExtents.y) + fabsf(direction.z) * region.halfExtents.z;
    if (across - distance < -cd::NearPlaneRoom || -across - distance > reach + cd::NearPlaneRoom) return false;
    const auto apart = [&](float a, float b, float c, float half) { return fminf(fminf(a, b), c) > half + room || fmaxf(fmaxf(a, b), c) < -(half + room); };
    return !(apart(corners[0].x, corners[1].x, corners[2].x, region.halfExtents.x) || apart(corners[0].y, corners[1].y, corners[2].y, region.halfExtents.y) ||
             apart(corners[0].z, corners[1].z, corners[2].z, region.halfExtents.z));
}

__device__ __forceinline__ void WriteRecord(Record *to, const Record &from) {
    uint4 w[3];
    __builtin_memcpy(w, &from, sizeof w);
#pragma unroll
    for (std::uint32_t k = 0u; k < 3u; ++k) reinterpret_cast<uint4 *>(to)[k] = w[k];
}

// New lists for all cars of the warp that are still driving.
__device__ __noinline__ static void MakeLists(const CudaPackedSceneHeader *packed, const Node *nodes, const std::uint32_t *orders, std::uint32_t root, float reach, float flatness, Block &b, Back *back, bool alive, const GmVec3 &lower,
                                       const GmVec3 &upper, Mine &mine) {
    const std::uint32_t lane = threadIdx.x;
    const auto *places = cd::SceneSection<CudaSceneSurfacePlace>(packed, packed->surfacePlaces);
    const auto *leaves = cd::SceneSection<CudaSceneMeshLeaf>(packed, packed->meshLeaves);
    NEAR_ROUND(10, 1);
    // Who shares with whom. (the records are not needed any more)
    float (*boxes)[32] = reinterpret_cast<float (*)[32]>(b.box);
    static_assert(BoxesInShared * 2u >= 6u * 32u);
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
    if (lane < sites) { b.stack[0][lane] = root; b.stack[1][lane] = lane << 16u | NoSurface; }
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
        if (have) { at = b.stack[0][top - 1u - lane]; where = b.stack[1][top - 1u - lane]; }
        if (lane == 0u) b.top = top - take;
        __syncthreads();
        if (have) {
            const Node node = cd::ReadScene(nodes + at);
            const std::uint32_t surface = where & 0xffffu;
            GmBoxAligned box = region(where >> 16u);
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
                    b.stack[0][slot] = node.child[k];
                    b.stack[1][slot] = surface != NoSurface ? where : (where & 0xffff0000u) | node.surface[k];
                }
            }
            if (leaf != 0u) {
                atomicAdd(&b.count[where >> 16u], static_cast<std::uint32_t>(__popc(leaf)));
                std::uint32_t slot = atomicAdd(&b.hits, static_cast<std::uint32_t>(__popc(leaf)));
                if (slot + __popc(leaf) > MostRecords) b.failed = 1u;
                else for (; leaf != 0u; leaf &= leaf - 1u, ++slot) {
                    back->hit[0][slot] = where;
                    back->hit[1][slot] = node.child[cd::LowestBit(leaf)] & ~LeafBit;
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
    if (hits >= MostRecords) { __syncthreads(); if (lane == 0u) b.failed = 2u; __syncthreads(); return; }
    NEAR_ROUND(12, hits); NEAR_ROUND(13, (hits + 31u) / 32u);
    // By site, and in a site as the walk through the whole scene comes to them.
    std::uint32_t before = 0u;
    for (std::uint32_t j = 0u; j < lane; ++j) before += b.count[j];
    __syncthreads();
    b.start[lane] = before; b.next[lane] = before;
    __syncthreads();
    for (std::uint32_t i = lane; i < hits; i += 32u) {
        const std::uint32_t where = back->hit[0][i], cell = back->hit[1][i];
        const std::uint32_t key = orders[where & 0xffffu] + cell, slot = atomicAdd(&b.next[where >> 16u], 1u);
        (slot < MostSorted ? b.keys[slot] : back->keys[slot]) = key;
        back->sorted[0][slot] = where; back->sorted[1][slot] = cell;
    }
    __syncthreads();
    for (std::uint32_t i = lane; i < hits; i += 32u) {
        const std::uint32_t where = back->sorted[0][i], cell = back->sorted[1][i], surface = where & 0xffffu, at = where >> 16u;
        const CudaSceneMeshLeaf leaf = cd::ReadScene(leaves + cell);
        const GmIso4 toWorld = cd::ReadScene(places + surface).localToWorld;
        const auto keyAt = [&](std::uint32_t j) { if (j < MostSorted) return b.keys[j]; return back->keys[j]; };
        const std::uint32_t key = keyAt(i), from = b.start[at], to = from + b.count[at];
        std::uint32_t rank = from;
        for (std::uint32_t j = from; j < to; ++j) rank += keyAt(j) < key ? 1u : 0u;
        const GmBoxAligned area = region(at);
        Record record;
        const bool near = PlaceTriangle(leaf, toWorld, area, reach, flatness, record.corners, record.room);
        record.cell = cell; record.surface = surface;
        WriteRecord(back->record + rank, record);
        std::uint32_t least = 0u, most = 0u;
        const auto axis = [&](float x, float y, float z, float low, float high, std::uint32_t shift) {
            const float steps = BoxSteps / (high - low), half = 0.5f * (low + high) - low;
            least |= Down((fminf(fminf(x, y), z) - record.room + half) * steps) << shift;
            most |= Up((fmaxf(fmaxf(x, y), z) + record.room + half) * steps) << shift;
        };
        axis(record.corners[0].x, record.corners[1].x, record.corners[2].x, b.site[0][at], b.site[3][at], 0u);
        axis(record.corners[0].y, record.corners[1].y, record.corners[2].y, b.site[1][at], b.site[4][at], 8u);
        axis(record.corners[0].z, record.corners[1].z, record.corners[2].z, b.site[2][at], b.site[5][at], 16u);
        if (!near) { least = 0x7f7f7fu; most = 0u; }
        if (rank < BoxesInShared) { b.box[0][rank] = least; b.box[1][rank] = most; } else { back->box[0][rank] = least; back->box[1][rank] = most; }
    }
    __syncthreads();
    if (members != 0u) { mine.first = b.start[site]; mine.count = b.count[site]; }
    __syncthreads();
}

// Where the shape is the unit sphere: false only if the exact collision finds no contact (as the present list's ReachesTriangle).
__device__ __forceinline__ bool ReachesUnit(const GmVec3 (&corners)[3], float room) {
    const GmVec3 normal = cd::Cross(cd::Subtract(corners[1], corners[0]), cd::Subtract(corners[2], corners[0]));
    const float normalSquared = cd::Dot(normal, normal), before = -cd::Dot(corners[0], normal), beforeSquared = before * before;
    const float reach = 1.0f + room, along = reach * reach * normalSquared - beforeSquared;
    if (along < 0.0f || (before < 0.0f && beforeSquared > room * room * normalSquared)) return false;
    bool apart = false;
#pragma unroll
    for (std::uint32_t k = 0u; k < 3u; ++k) {
        const GmVec3 edge = cd::Subtract(corners[k == 2u ? 0u : k + 1u], corners[k]);
        const float beyond = -cd::Dot(corners[k], cd::Cross(edge, normal));
        apart = apart || (beyond > 0.0f && beyond * beyond > cd::Dot(edge, edge) * along * 1.0001f);
    }
    return !apart;
}

__device__ __forceinline__ std::uint32_t Pooled(std::uint32_t lane, std::uint32_t shape, std::uint32_t record) { return lane << 27u | shape << 24u | record; }
__device__ __forceinline__ std::uint32_t MostOf(std::uint32_t v) {
#pragma unroll
    for (std::uint32_t k = 1u; k < 32u; k <<= 1u) { const std::uint32_t o = __shfl_xor_sync(0xffffffffu, v, k); if (o > v) v = o; }
    return v;
}
__device__ __forceinline__ float Dot3(float ax, float ay, float az, float bx, float by, float bz) { return fmaf(az, bz, fmaf(ay, by, ax * bx)); }  // (not for the exact arithmetic)
__device__ __forceinline__ float3 Cross3(const float3 &a, const float3 &b) { return make_float3(fmaf(a.y, b.z, -(a.z * b.y)), fmaf(a.z, b.x, -(a.x * b.z)), fmaf(a.x, b.y, -(a.y * b.x))); }

// The pools of a warp, worked off by all its threads in step: no loop's length differs between them.
struct Search {
    const CudaPackedSceneHeader *packed;
    const Car &car;
    const Ground *ground;
    Block &b;
    Back *back;
    std::uint32_t lane, before, items = 0u, pairs = 0u, pooled = 0u, touches = 0u;
    bool room = true;

    __device__ __forceinline__ void Publish(const Mine &mine, const GmIso4 &pose, const float (&wheelY)[4]) {
        const GmMat3 &r = pose.rotation;
        const GmVec3 from = cd::Subtract(cd::Scale(cd::Add(mine.lower, mine.upper), 0.5f), pose.translation);
        b.pose[lane][0] = make_float4(r.basisX.x, r.basisX.y, r.basisX.z, from.x);
        b.pose[lane][1] = make_float4(r.basisY.x, r.basisY.y, r.basisY.z, from.y);
        b.pose[lane][2] = make_float4(r.basisZ.x, r.basisZ.y, r.basisZ.z, from.z);
        b.pose[lane][3] = make_float4(wheelY[0], wheelY[1], wheelY[2], wheelY[3]);
        b.place[lane] = make_float4(pose.translation.x, pose.translation.y, pose.translation.z, 0.0f);
        b.touches[lane] = 0u;
    }
    // A record in a car's space.
    __device__ __forceinline__ void Place(std::uint32_t item, float3 (&c)[3], float &its, float (&y)[4]) const {
        const float4 *const p = b.pose[item >> 11u];
        const float4 r0 = p[0], r1 = p[1], r2 = p[2], w = p[3];
        const Record t = ReadBack(back->record + (item & 2047u));
        its = t.room;
        y[0] = w.x; y[1] = w.y; y[2] = w.z; y[3] = w.w;
#pragma unroll
        for (std::uint32_t k = 0u; k < 3u; ++k) {
            const float x = t.corners[k].x + r0.w, yy = t.corners[k].y + r1.w, z = t.corners[k].z + r2.w;
            c[k] = make_float3(Dot3(x, yy, z, r0.x, r0.y, r0.z), Dot3(x, yy, z, r1.x, r1.y, r1.z), Dot3(x, yy, z, r2.x, r2.y, r2.z));
        }
    }
    // Where a car's shape is, by the exact code's own operations.
    __device__ __forceinline__ GmIso4 ShapeWorld(std::uint32_t whose, std::uint32_t s) const {
        const float4 *const p = b.pose[whose];
        const float4 r0 = p[0], r1 = p[1], r2 = p[2], w = p[3], t = b.place[whose];
        const Shape &shape = car.shape[s];
        const float y[4] = {w.x, w.y, w.z, w.w};
        const GmIso4 inCar = {{{shape.axis[0], shape.axis[1], shape.axis[2]}, {shape.axis[3], shape.axis[4], shape.axis[5]}, {shape.axis[6], shape.axis[7], shape.axis[8]}},
                              {shape.center[0], shape.wheel < 4u ? WheelAt(y, shape.wheel) : shape.center[1], shape.center[2]}};
        return cd::Compose(inCar, GmIso4{{{r0.x, r0.y, r0.z}, {r1.x, r1.y, r1.z}, {r2.x, r2.y, r2.z}}, {t.x, t.y, t.z}});
    }

    // 4. The exact collision.
    __device__ __forceinline__ void Exact() {
        const auto *places = cd::SceneSection<CudaSceneSurfacePlace>(packed, packed->surfacePlaces);
        const auto *leaves = cd::SceneSection<CudaSceneMeshLeaf>(packed, packed->meshLeaves);
        const auto *materials = cd::SceneSection<std::uint32_t>(packed, packed->materials);
        for (std::uint32_t i = 0u; i < pooled; i += 32u) {
            bool found = false;
            Touch touch;
            std::uint32_t whose = 0u, s = 0u;
            if (i + lane < pooled) {
                const std::uint32_t it = b.pool[i + lane];
                whose = it >> 27u; s = it >> 24u & 7u;
                const Record *const record = back->record + (it & 0xffffffu);
                const std::uint32_t cell = record->cell, surface = record->surface;
                const GmIso4 shapeWorld = ShapeWorld(whose, s);
                const Shape &shape = car.shape[s];
                const GmVec3 radii = {shape.radius[0], shape.radius[1], shape.radius[2]}, inverseRadii = {shape.perRadius[0], shape.perRadius[1], shape.perRadius[2]};
                const CudaSceneSurfacePlace place = cd::ReadScene(places + surface);
                const CudaSceneMeshLeaf leaf = cd::ReadScene(leaves + cell);
                const Ground its = cd::ReadScene(ground + surface);
                const cd::ShapeOnMesh placed = cd::PlaceShapeOnMesh<false>(place.worldToLocal, radii, inverseRadii, shapeWorld);
                cd::SphereContact contact;
                GmVec3 face;
                if (cd::BoundsIntersect(cd::TransformBox({{0.0f, 0.0f, 0.0f}, radii}, shapeWorld), place.worldBounds) && cd::BoundsIntersect(placed.box, leaf.bounds) &&
                    cd::CollideLeaf<false>(placed, radii.y, leaf.vertices, face, contact)) {
                    // (AddLeafContact)
                    const GmIso4 meshToEllipsoid = cd::Inverse(placed.toMesh);
                    const GmIso4 contactToWorld = cd::Compose(cd::MultInverse(cd::DiagonalTransform(radii, {0.0f, 0.0f, 0.0f}), meshToEllipsoid), place.localToWorld);
                    const GmIso4 normalToWorld = cd::Compose(cd::MultInverse(cd::DiagonalTransform(inverseRadii, {0.0f, 0.0f, 0.0f}), meshToEllipsoid), place.localToWorld);
                    touch.point = cd::TransformPoint(contactToWorld, contact.point);
                    touch.normal = cd::Normalize(cd::TransformEllipsoidNormal(contact.normal, normalToWorld.rotation), cd::DirectionEpsilonSquared);
                    touch.separation = cd::TransformDirection(contactToWorld.rotation, contact.separation);
                    touch.face = face;
                    const std::uint32_t local = cd::LocalMaterialIndex(GmLocalMaterialIndex::FromIndex(static_cast<std::uint16_t>(leaf.material)));
                    const std::uint32_t material = local < its.materialCount ? materials[its.firstMaterial + local] : static_cast<std::uint32_t>(EPlugSurfaceMaterialId_Concrete);
                    touch.what = material | (contact.primary ? 1u << 8u : 0u) | s << 9u | (place.contactRank >> 29u == 0u ? 1u << 12u : 0u);
                    touch.surface = surface; touch.actor = place.actorIndex; touch.record = it & 0xffffffu;
                    found = true;
                }
            }
            const std::uint32_t who = __ballot_sync(0xffffffffu, found);
            if (found) {
                const std::uint32_t at = touches + __popc(who & before);
                const std::uint32_t slot = atomicAdd(&b.touches[whose], 1u);
                if (at < MostContacts && slot < ContactsOfCar) {
                    uint4 w[4];
                    __builtin_memcpy(w, &touch, sizeof w);
                    uint4 *const to = reinterpret_cast<uint4 *>(back->touch + at);
#pragma unroll
                    for (std::uint32_t k = 0u; k < 4u; ++k) to[k] = w[k];
                    back->tag[slot][whose] = {touch.point.x, at << 4u | s << 1u | (touch.what >> 8u & 1u)};
                }
            }
            touches += __popc(who);
        }
        NEAR_ROUND(6, pooled); NEAR_ROUND(7, (pooled + 31u) / 32u);
        pooled = 0u;
        __syncthreads();
        if (touches > MostContacts) room = false;
    }

    // 3. The triangle against the ellipsoid.
    __device__ __forceinline__ void Third() {
        for (std::uint32_t i = 0u; i < pairs; i += 32u) {
            bool found = false;
            std::uint32_t what = 0u;
            if (i + lane < pairs) {
                const std::uint32_t pair = b.pair[i + lane], item = b.item[pair >> 3u], s = pair & 7u;
                float3 c[3];
                GmVec3 u[3];
                float its, y[4];
                Place(item, c, its, y);
                const Shape &shape = car.shape[s];
                const float cy = shape.wheel < 4u ? WheelAt(y, shape.wheel) : shape.center[1];
#pragma unroll
                for (std::uint32_t k = 0u; k < 3u; ++k) {
                    const float px = c[k].x - shape.center[0], py = c[k].y - cy, pz = c[k].z - shape.center[2];
                    u[k] = {Dot3(px, py, pz, shape.axis[0], shape.axis[1], shape.axis[2]) * shape.perRadius[0], Dot3(px, py, pz, shape.axis[3], shape.axis[4], shape.axis[5]) * shape.perRadius[1],
                            Dot3(px, py, pz, shape.axis[6], shape.axis[7], shape.axis[8]) * shape.perRadius[2]};
                }
                found = ReachesUnit(u, its * shape.perLeast);
                what = Pooled(item >> 11u, s, item & 2047u);
            }
            const std::uint32_t who = __ballot_sync(0xffffffffu, found);
            if (pooled + 32u > PoolCapacity) { __syncthreads(); Exact(); }
            if (found) b.pool[pooled + __popc(who & before)] = what;
            pooled += __popc(who);
        }
        NEAR_ROUND(4, pairs); NEAR_ROUND(5, (pairs + 31u) / 32u);
        pairs = 0u;
        __syncthreads();
    }

    // 2. The triangle's box and plane against each shape.
    __device__ __forceinline__ void Second() {
        for (std::uint32_t i = 0u; i < items; i += 32u) {
            std::uint32_t meets = 0u;
            if (i + lane < items) {
                float3 c[3];
                float its, y[4];
                Place(b.item[i + lane], c, its, y);
                const float lowX = fminf(fminf(c[0].x, c[1].x), c[2].x) - its, lowY = fminf(fminf(c[0].y, c[1].y), c[2].y) - its, lowZ = fminf(fminf(c[0].z, c[1].z), c[2].z) - its;
                const float highX = fmaxf(fmaxf(c[0].x, c[1].x), c[2].x) + its, highY = fmaxf(fmaxf(c[0].y, c[1].y), c[2].y) + its, highZ = fmaxf(fmaxf(c[0].z, c[1].z), c[2].z) + its;
                const float3 n = Cross3(make_float3(c[1].x - c[0].x, c[1].y - c[0].y, c[1].z - c[0].z), make_float3(c[2].x - c[0].x, c[2].y - c[0].y, c[2].z - c[0].z));
                const float slack = its * sqrtf(Dot3(n.x, n.y, n.z, n.x, n.y, n.z)) * 1.0001f, plane = Dot3(n.x, n.y, n.z, c[0].x, c[0].y, c[0].z);
                const float xx = n.x * n.x, yy = n.y * n.y, zz = n.z * n.z, xy = n.x * n.y, yz = n.y * n.z, zx = n.z * n.x;
#pragma unroll
                for (std::uint32_t s = 0u; s < 8u; ++s) {
                    const Shape &shape = car.shape[s];
                    const float cy = shape.wheel < 4u ? WheelAt(y, shape.wheel) : shape.center[1];
                    // (the center behind the plane, or farther before it than the ellipsoid reaches)
                    const float off = fmaf(n.z, shape.center[2], fmaf(n.y, cy, fmaf(n.x, shape.center[0], -plane))), beyond = off - slack;
                    const float reach = fmaf(zx, shape.support[5], fmaf(yz, shape.support[4], fmaf(xy, shape.support[3], fmaf(zz, shape.support[2], fmaf(yy, shape.support[1], xx * shape.support[0])))));
                    const bool may = (lowX <= shape.high[0]) & (highX >= shape.low[0]) & (lowY <= cy + shape.half[1]) & (highY >= cy - shape.half[1]) & (lowZ <= shape.high[2]) & (highZ >= shape.low[2]) &
                            (off >= -slack) & ((beyond <= 0.0f) | (beyond * beyond <= reach));
                    if (may) meets |= 1u << s;
                }
            }
            if (pairs + 256u > PairCapacity) { __syncthreads(); Third(); }
#pragma unroll
            for (std::uint32_t s = 0u; s < 8u; ++s) {
                const bool one = (meets >> s & 1u) != 0u;
                const std::uint32_t who = __ballot_sync(0xffffffffu, one);
                if (one) b.pair[pairs + __popc(who & before)] = static_cast<std::uint16_t>((i + lane) << 3u | s);
                pairs += __popc(who);
            }
        }
        NEAR_ROUND(2, items); NEAR_ROUND(3, (items + 31u) / 32u);
        __syncthreads();
        Third();
        items = 0u;
        __syncthreads();
    }

    // 1. The triangles' boxes against the car's.
    __device__ __forceinline__ void First(const Mine &mine, bool turn, const GmVec3 &lower, const GmVec3 &upper) {
        const auto steps = [](float low, float high) { return BoxSteps / (high - low); };
        const GmVec3 scale = {steps(mine.lower.x, mine.upper.x), steps(mine.lower.y, mine.upper.y), steps(mine.lower.z, mine.upper.z)};
        const std::uint32_t least = Down((lower.x - mine.lower.x) * scale.x) | Down((lower.y - mine.lower.y) * scale.y) << 8u | Down((lower.z - mine.lower.z) * scale.z) << 16u;
        const std::uint32_t most = Up((upper.x - mine.lower.x) * scale.x) | Up((upper.y - mine.lower.y) * scale.y) << 8u | Up((upper.z - mine.lower.z) * scale.z) << 16u | 0x808080u;
        const std::uint32_t length = turn && mine.count != NoList ? mine.count : 0u, longest = MostOf(length);
        for (std::uint32_t from = 0u; from < longest; from += 32u) {
            std::uint32_t mask = 0u;
            for (std::uint32_t k = 0u; k < 32u && from + k < longest; k += 4u) {
#pragma unroll
                for (std::uint32_t j = k; j < k + 4u; ++j) {
                    if (from + j < length) {
                        const std::uint32_t low = BoxAt(b, back, 0u, mine.first + from + j), high = BoxAt(b, back, 1u, mine.first + from + j);
                        mask |= ((((high | 0x808080u) - least) & (most - low) & 0x808080u) == 0x808080u ? 1u : 0u) << j;
                    }
                }
            }
            for (;;) {
                const std::uint32_t who = __ballot_sync(0xffffffffu, mask != 0u);
                if (who == 0u) break;
                if (items + 32u > ItemCapacity) { __syncthreads(); Second(); }
                if (mask != 0u) b.item[items + __popc(who & before)] = static_cast<std::uint16_t>(lane << 11u | (mine.first + from + cd::LowestBit(mask)));
                mask &= mask - 1u;
                items += __popc(who);
            }
        }
        NEAR_ROUND(0, 1); NEAR_ROUND(1, longest);
        __syncthreads();
        Second();
        Exact();
    }
};

// Whether the left of two contacts of a car comes before the right one, where their first values are the same: 1 or 0; 2: nobody knows without the present way.
__device__ __noinline__ static std::uint32_t Before(const Touch *left, const Touch *right) {
    const float l[9] = {left->point.x, left->point.y, left->point.z, left->normal.x, left->normal.y, left->normal.z, left->separation.x, left->separation.y, left->separation.z};
    const float r[9] = {right->point.x, right->point.y, right->point.z, right->normal.x, right->normal.y, right->normal.z, right->separation.x, right->separation.y, right->separation.z};
    for (std::uint32_t k = 0u; k < 9u; ++k) if (l[k] != r[k]) return l[k] > r[k] ? 1u : 0u;
    // The same in all: as they were found (MergeShapeContacts: a face's own first, then the walk through the scene).
    if (((left->what ^ right->what) >> 9u & 7u) != 0u) return 2u;
    if (((left->what ^ right->what) >> 8u & 1u) != 0u) return left->what >> 8u & 1u;
    // (the game's sort keeps no order among equals: only where the answer can't see it does any do)
    std::uint32_t other = (left->what ^ right->what) | (left->surface ^ right->surface) | (left->actor ^ right->actor);
    for (std::uint32_t k = 0u; k < 9u; ++k) other |= __float_as_uint(l[k]) ^ __float_as_uint(r[k]);
    if (other != 0u) return 2u;
    return left->record < right->record ? 1u : 0u;
}

// A car's contacts for the answer to them, in the present way's order. count: NoList if they have to be found in the present way.
struct Touches {
    Block *b;
    const Back *back;
    const Car *car;
    std::uint32_t collisionCount = 0u, replacementOverflowCount = 0u;
    float replacementSumX = 0.0f, replacementSumY = 0.0f, replacementSumZ = 0.0f;
    col::OverflowReason overflowReason = col::OverflowReason::None;
    struct One { GmVec3 separation, impulseNormal, contactPoint; std::uint32_t materialA, materialB, movingShapeIndex, staticSurfaceIndex, staticActorIndex; };
    __device__ __forceinline__ One Ordered(std::uint32_t index) const {
        const Touch t = ReadBack(back->touch + (index < ContactsInShared ? b->touch[index][threadIdx.x] : back->order[index][threadIdx.x]));
        const std::uint32_t s = t.what >> 9u & 7u;
        return {t.separation, t.normal, t.point, car->shape[s].material, t.what & 0xffu, s, t.surface, t.actor};
    }
};

// 5. A contact that is no face's own goes if it belongs to one of the same shape (MergeShapeContacts); the rest in the order of the answer. Returns how many; NoList: the present way.
__device__ __forceinline__ std::uint32_t Order(Block &b, Back *back) {
    constexpr std::uint32_t Gone = 1u << 31u;
    const std::uint32_t lane = threadIdx.x, found = b.touches[lane], count = found <= ContactsOfCar ? found : 0u, longest = MostOf(count);
    const auto firstAt = [&](std::uint32_t i) { if (i < ContactsInShared) return b.first[i][lane]; return back->tag[i][lane].first; };
    std::uint32_t faces = 0u, others = 0u;  // the shapes that have such contacts
    for (std::uint32_t i = 0u; i < longest; ++i) {
        if (i < count) {
            const Back::Tag tag = back->tag[i][lane];
            if (i < ContactsInShared) b.first[i][lane] = tag.first;
            const std::uint32_t shape = 1u << (tag.what >> 1u & 7u);
            if ((tag.what & 1u) != 0u) faces |= shape; else others |= shape;
        }
    }
    NEAR_ROUND(8, longest); NEAR_ROUND(9, longest * longest);
    std::uint32_t kept = count;
    if (__any_sync(0xffffffffu, (faces & others) != 0u)) {
        for (std::uint32_t i = 0u; i < longest; ++i) {
            const std::uint32_t t = i < count ? back->tag[i][lane].what : 1u;
            if ((t & 1u) == 0u && (faces >> (t >> 1u & 7u) & 1u) != 0u) {
                const Touch one = ReadBack(back->touch + (t >> 4u));
                bool gone = false;
                for (std::uint32_t j = 0u; j < count && !gone; ++j) {
                    const std::uint32_t o = back->tag[j][lane].what;
                    if ((o & 1u) != 0u && ((o ^ t) & 14u) == 0u) {
                        const Touch other = ReadBack(back->touch + (o >> 4u));
                        gone = cd::NearlyEqual(one.face, other.face) || cd::SphereNormalAlignment < cd::Dot(one.normal, other.normal);
                    }
                }
                if (gone) {
                    if (i < ContactsInShared) b.first[i][lane] = -INFINITY;
                    back->tag[i][lane] = {-INFINITY, Gone | t};
                    --kept;
                }
            }
        }
    }
    bool unknown = found > ContactsOfCar;
#ifdef NEAR_DEBUG
    if (unknown) std::printf("%u contacts\n", found);
#endif
    for (std::uint32_t i = 0u; i < longest; ++i) {
        const float x = i < count ? firstAt(i) : -INFINITY;
        std::uint32_t rank = 0u, equal = 0u;
        for (std::uint32_t j = 0u; j < longest; ++j) {
            if (j < count) {
                const float y = firstAt(j);
                rank += y > x ? 1u : 0u;   // (the greatest first)
                equal += y == x ? 1u : 0u;
            }
        }
        if (x != -INFINITY) {
            const std::uint32_t it = back->tag[i][lane].what >> 4u;
            if (equal > 1u) {
                for (std::uint32_t j = 0u; j < count; ++j) {
                    if (j != i && firstAt(j) == x) {
                        const std::uint32_t first = Before(back->touch + (back->tag[j][lane].what >> 4u), back->touch + it);
                        if (first == 2u) unknown = true;
#ifdef NEAR_DEBUG
                        if (first == 2u) { const Touch &p = back->touch[back->tag[j][lane].what >> 4u], &q = back->touch[it]; static int n = 0; if (n++ < 6) std::printf("tie: %x %x, surfaces %u %u, actors %u %u, count %u, x %g y %g z %g, faces %g %g %g; %g %g %g\n", p.what, q.what, p.surface, q.surface, p.actor, q.actor, count, p.point.x, p.point.y, p.point.z, p.face.x, p.face.y, p.face.z, q.face.x, q.face.y, q.face.z); }
#endif
                        rank += first & 1u;
                    }
                }
            }
            if (rank < ContactsInShared) b.touch[rank][lane] = static_cast<std::uint16_t>(it); else back->order[rank][lane] = it;
        }
    }
    return unknown ? NoList : kept;
}
}  // namespace nearlist
