// The GPU engine's collision with the lane's kept list of near triangles (src/twin/gpu/tw_gpu_near.cuh) against its walk of the
// tree, on the processor: cars of several sizes on random ways through random triangles (blocks, slopes, slivers, needles).
// Every contact has to have the same bits. The source runs as it is, one lane at a time, with CUDA's words spelled out here.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define __HIPCC__ 1   // (no inline assembly of NVIDIA's)
#define __HIP_DEVICE_COMPILE__ 1
#define TW_HIP_HOST_TEST 1
#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __constant__ static
struct uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

static std::uint64_t gSeed = 88172645463325252ull;
static unsigned Rand() {
    gSeed ^= gSeed << 13;
    gSeed ^= gSeed >> 7;
    gSeed ^= gSeed << 17;
    return static_cast<unsigned>(gSeed >> 20);
}
static float Rnd(float lo, float hi) { return lo + (hi - lo) * static_cast<float>(Rand() & 0xFFFFFFu) / 16777216.0f; }
// a warp-mate now and then says something else
static bool Mate() { return Rand() % 16u == 0u; }
inline bool __any_sync(unsigned, bool p) { return p || Mate(); }
inline bool __all_sync(unsigned, bool p) { return p && !Mate(); }
inline unsigned __ballot_sync(unsigned, bool p) { return p ? 1u : 0u; }
inline unsigned __activemask() { return 1u; }
template <class T> T __reduce_max_sync(unsigned, T v) { return v; }
template <class T> T __reduce_min_sync(unsigned, T v) { return v; }
template <class T> T __reduce_add_sync(unsigned, T v) { return v; }
inline long long clock64() { return 0; }
inline int __ffs(unsigned v) { return __builtin_ffs(static_cast<int>(v)); }
inline int __ffsll(unsigned long long v) { return __builtin_ffsll(static_cast<long long>(v)); }
inline int __clz(unsigned v) { return v == 0u ? 32 : __builtin_clz(v); }
inline int __popc(unsigned v) { return __builtin_popcount(v); }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline float __uint_as_float(unsigned b) { float f; std::memcpy(&f, &b, 4); return f; }
inline unsigned __float_as_uint(float f) { unsigned b; std::memcpy(&b, &f, 4); return b; }
inline int __float_as_int(float f) { int b; std::memcpy(&b, &f, 4); return b; }
inline float __int_as_float(int b) { float f; std::memcpy(&f, &b, 4); return f; }
inline unsigned __float2uint_rd(float v) {
    const float f = std::floor(v);
    return !(f > 0.0f) ? 0u : f >= 4294967296.0f ? 0xFFFFFFFFu : static_cast<unsigned>(f);
}
template <class T> T __ldg(const T *p) { return *p; }
template <class T> T atomicAdd(T *p, T v) { const T old = *p; *p += v; return old; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline int min(int a, int b) { return a < b ? a : b; }
inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
struct LaneIndex { unsigned x; };
static LaneIndex threadIdx{0u};

// what the kept list does, counted: [7] lists that did not fit
static unsigned long long gCount[16];
#define TW_NEAR_COUNT(what, by) (gCount[what] += static_cast<unsigned long long>(by))

#include "tw_gpu_world.cpp"
#include "tw_gpu_k_detect.cu"

namespace {

using namespace tw;
using namespace tw::gpu;

struct Scene {   // a world pack's arrays, as far as BuildHostWorld reads them
    std::vector<Tri> tris;
    std::vector<world::TriInfo> info;
    std::vector<world::Instance> instances;
    std::vector<world::Model> models;
    std::vector<world::ModelTri> modelTris;
    std::vector<world::Vec3f> verts;
    std::vector<world::Actor> actors;
    HostWorld host;
    std::vector<RankN> ranks;
    dev::DevWorld dev{};
};

void AddTriangles(Scene &s, const float iso[12], const std::vector<world::Vec3f> &corners) {   // one instance; three corners each
    const std::uint32_t model = static_cast<std::uint32_t>(s.models.size()), n = static_cast<std::uint32_t>(corners.size() / 3u);
    world::Model m{};
    m.firstTri = static_cast<std::uint32_t>(s.modelTris.size());
    m.triCount = n;
    m.firstVert = static_cast<std::uint32_t>(s.verts.size());
    m.vertCount = 3u * n;
    s.models.push_back(m);
    world::Instance in{};
    std::memcpy(in.iso, iso, sizeof in.iso);
    in.model = model;
    in.actor = model;
    in.firstTri = static_cast<std::uint32_t>(s.tris.size());
    in.triCount = n;
    s.instances.push_back(in);
    world::Actor a{};
    a.peerZ[2] = 1.0f;
    a.peerId = model + 1u;
    a.trigger = world::kNoTrigger;
    s.actors.push_back(a);
    for (std::uint32_t t = 0; t < n; ++t) {
        world::ModelTri mt{};
        Tri w{};
        for (int c = 0; c < 3; ++c) {
            const world::Vec3f &p = corners[3u * t + static_cast<std::uint32_t>(c)];
            mt.v[c] = 3u * t + static_cast<std::uint32_t>(c);
            s.verts.push_back(p);
            for (int k = 0; k < 3; ++k) {
                w.v[c][k] = ((iso[k] * p.x + iso[3 + k] * p.y) + iso[6 + k] * p.z) + iso[9 + k];
                w.lo[k] = c == 0 ? w.v[c][k] : std::min(w.lo[k], w.v[c][k]);
                w.hi[k] = c == 0 ? w.v[c][k] : std::max(w.hi[k], w.v[c][k]);
            }
        }
        w.meta = model << kMetaActorShift | (Rand() % 20u);
        world::TriInfo ti{};
        ti.instance = model;
        ti.modelTri = t;
        ti.fvOrder = static_cast<std::uint32_t>(s.tris.size());
        ti.trigger = world::kNoTrigger;
        s.modelTris.push_back(mt);
        s.tris.push_back(w);
        s.info.push_back(ti);
    }
}

void Rotation(float m[9], float yaw, float pitch, float roll) {   // columns
    const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch), cr = std::cos(roll), sr = std::sin(roll);
    const float r[9] = {cy * cr + sy * sp * sr, cp * sr, -sy * cr + cy * sp * sr, -cy * sr + sy * sp * cr, cp * cr, sy * sr + cy * sp * cr, sy * cp, -sp, cy * cp};
    std::copy(r, r + 9, m);
}

void Finish(Scene &s, const collide::CarShapes &car) {
    world::WorldPackView v;
    v.tris = {s.tris.data(), s.tris.size()};
    v.triInfo = {s.info.data(), s.info.size()};
    v.instances = {s.instances.data(), s.instances.size()};
    v.models = {s.models.data(), s.models.size()};
    v.modelTris = {s.modelTris.data(), s.modelTris.size()};
    v.modelVerts = {s.verts.data(), s.verts.size()};
    v.actors = {s.actors.data(), s.actors.size()};
    std::string error;
    if (!BuildHostWorld(v, car, &s.host, &error)) {
        std::printf("FAIL %s\n", error.c_str());
        std::exit(1);
    }
    BuildTriangleTree(Quantized, &s.host, true);   // (these maps' runs lie well: they would not get it)
    const HostWorld &h = s.host;
    s.ranks.resize(h.rank.size());
    for (std::size_t r = 0; r < s.ranks.size(); ++r) {   // CollisionPacks' upload
        RankN &o = s.ranks[r];
        for (int a = 0; a < 4; ++a) o.plane[a] = h.plane[4u * r + static_cast<std::size_t>(a)];
        o.instance = h.rank[r].instance;
        o.tri = h.rank[r].tri;
        for (int j = 0; j < 9; ++j) o.v[j] = h.verts[std::size_t(9) * h.rank[r].modelTri + static_cast<std::size_t>(j)];
        bool axes = true;
        for (int j = 0; j < 9; ++j) {
            const float m = h.iso[std::size_t(12) * o.instance + static_cast<std::size_t>(j)];
            axes &= m == 0.0f || m == 1.0f || m == -1.0f;
        }
        o.modelTri = h.rank[r].modelTri | (axes ? kRankAxes : 0u);
    }
    dev::DevWorld &d = s.dev;
    d.car = h.car;
    d.k = h.k;
    d.qnodes = h.qnodes.data();
    d.rankBox = h.rankBox.data();
    d.rankN = s.ranks.data();
    d.rankE = h.edge.data();
    d.iso = h.iso.data();
    d.outRec = h.outRec.data();
    d.normals = nullptr;
    d.root = h.root;
    d.triRoot = h.triRoot;
    d.stats = nullptr;
    d.repeat = 1;
}

// A ground of squares, blocks on it, slopes, thin and tiny triangles; `dense`: many of them in one place.
void Build(Scene &s, const collide::CarShapes &car, bool dense) {
    const float flat[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    const float o = 500.0f;   // away from the origin, as on a map
    const int side = 8;
    for (int x = 0; x < side; ++x)
        for (int z = 0; z < side; ++z) {
            float iso[12];
            std::copy(flat, flat + 12, iso);
            iso[9] = o + 8.0f * static_cast<float>(x);
            iso[10] = 16.0f;
            iso[11] = o + 8.0f * static_cast<float>(z);
            AddTriangles(s, iso, {{0, 0, 0}, {0, 0, 8}, {8, 0, 8}, {0, 0, 0}, {8, 0, 8}, {8, 0, 0}});
        }
    const int things = dense ? 260 : 90;
    for (int i = 0; i < things; ++i) {
        float iso[12];
        const bool turned = Rand() % 3u != 0u;
        Rotation(iso, turned ? Rnd(-3.0f, 3.0f) : 0.0f, turned ? Rnd(-0.6f, 0.6f) : 0.0f, turned ? Rnd(-0.6f, 0.6f) : 0.0f);
        const float room = dense ? 14.0f : 64.0f;
        iso[9] = o + Rnd(0.0f, room);
        iso[10] = 16.0f + Rnd(-0.3f, 1.2f);
        iso[11] = o + Rnd(0.0f, room);
        std::vector<world::Vec3f> c;
        const unsigned kind = Rand() % 4u;
        const int n = 1 + static_cast<int>(Rand() % 12u);
        for (int t = 0; t < n; ++t) {
            const world::Vec3f a{Rnd(-2.0f, 2.0f), Rnd(-0.5f, 0.5f), Rnd(-2.0f, 2.0f)};
            const float size = kind == 0u ? 3.0f : kind == 1u ? 0.05f : 1.0f;
            world::Vec3f p{a.x + Rnd(-size, size), a.y + Rnd(-size, size) * 0.3f, a.z + Rnd(-size, size)};
            world::Vec3f q{a.x + Rnd(-size, size), a.y + Rnd(-size, size) * 0.3f, a.z + Rnd(-size, size)};
            if (kind == 2u) {   // a sliver: the third corner next to the edge, here and there on it
                const float f = Rnd(0.0f, 1.0f), off = Rand() % 8u == 0u ? 0.0f : Rnd(0.0f, 2e-3f);
                q = {a.x + (p.x - a.x) * f + off, a.y + (p.y - a.y) * f, a.z + (p.z - a.z) * f};
            }
            c.push_back(a);
            c.push_back(p);
            c.push_back(q);
        }
        AddTriangles(s, iso, c);
    }
    Finish(s, car);
}

collide::CarShapes Car(float size) {   // four body shapes, four wheels, about as the Stadium car's
    collide::CarShapes car;
    static const float at[8][3] = {{0, 0.5f, 0.3f}, {0, 0.55f, 1.6f}, {0, 0.5f, -1.2f}, {0, 0.8f, -0.3f},
                                   {0.86f, 0.35f, 1.8f}, {-0.86f, 0.35f, 1.8f}, {0.89f, 0.35f, -1.2f}, {-0.89f, 0.35f, -1.2f}};
    static const float rad[8][3] = {{0.9f, 0.3f, 1.4f}, {0.5f, 0.2f, 0.7f}, {0.8f, 0.25f, 0.8f}, {0.45f, 0.3f, 0.9f},
                                    {0.18f, 0.364f, 0.364f}, {0.18f, 0.364f, 0.364f}, {0.18f, 0.364f, 0.364f}, {0.18f, 0.364f, 0.364f}};
    for (int k = 0; k < 8; ++k) {
        collide::CarShape &sh = car.shape[k];
        sh.wheel = k < 4 ? -1 : k - 4;
        collide::Iso pose{};
        float turn[9];
        Rotation(turn, 0.0f, k < 4 ? 0.05f * static_cast<float>(k) : 0.0f, 0.0f);
        std::memcpy(&pose.r, turn, sizeof turn);
        for (int a = 0; a < 3; ++a) {
            pose.t[a] = at[k][a] * size;
            sh.radii[a] = rad[k][a] * size;
        }
        sh.bodyPose = pose;
        if (k >= 4) car.wheelRest[k - 4] = pose;
    }
    return car;
}

unsigned long long gCalls, gContacts, gLost, gWrong;

bool Same(const GpuContacts &walk, const GpuContacts &other, const char *what, const float pos[3]) {
    const std::size_t bytes = static_cast<std::size_t>(walk.n) * sizeof walk.c[0];
    if (walk.n == other.n && walk.overflow == other.overflow && walk.rawLost == other.rawLost && std::memcmp(walk.c, other.c, bytes) == 0) return true;
    if (gWrong++ < 5u)
        std::printf("differs at %.9g %.9g %.9g: %d (%u lost) contacts from the walk, %d (%u lost) from the %s\n", static_cast<double>(pos[0]), static_cast<double>(pos[1]),
                    static_cast<double>(pos[2]), walk.n, walk.rawLost, other.n, other.rawLost, what);
    return false;
}

void Compare(const Scene &s, const CarShapesG &car, const float pos[3], const float turn[9], const float absorb[4], const float vel[3], dev::NearKept &kept) {
    model::M3 R;
    std::memcpy(&R, turn, sizeof R);
    GpuContacts walk, list;
    dev::DetectScaled(s.dev, car, pos, R, absorb, walk);
    dev::DetectScaledKept(s.dev, car, pos, R, absorb, vel, kept, list);
    ++gCalls;
    gContacts += static_cast<unsigned long long>(walk.n);
    Same(walk, list, "list", pos);
    if (s.host.slots.empty()) {
        std::printf("FAIL no tree over the triangles\n");
        std::exit(1);
    }
    dev::DevWorld dense = s.dev;
    dense.slots = s.host.slots.data();
    GpuContacts tree;
    dev::DetectScaled(dense, car, pos, R, absorb, tree);
    if (walk.rawLost == 0u) Same(walk, tree, "tree over the triangles", pos);   // (what the walk had no room for, the tree may have)
    else ++gLost;
}

void Drive(const Scene &s, const CarShapesG &car, int ticks, float room, dev::NearKept &kept) {
    float pos[3] = {500.0f + Rnd(0.0f, room), 16.0f + Rnd(-0.1f, 1.0f), 500.0f + Rnd(0.0f, room)}, vel[3] = {Rnd(-60.0f, 60.0f), 0.0f, Rnd(-60.0f, 60.0f)};
    float yaw = Rnd(-3.0f, 3.0f), pitch = 0.0f, roll = 0.0f, absorb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < ticks; ++t) {
        for (int a = 0; a < 3; a += 2) {
            pos[a] += vel[a] * 0.01f;
            if (pos[a] < 500.0f || pos[a] > 500.0f + room) vel[a] = -vel[a];
        }
        pos[1] = std::min(17.5f, std::max(15.8f, pos[1] + Rnd(-0.03f, 0.03f)));
        yaw += Rnd(-0.05f, 0.05f);
        pitch = std::min(0.5f, std::max(-0.5f, pitch + Rnd(-0.05f, 0.05f)));
        roll = std::min(0.5f, std::max(-0.5f, roll + Rnd(-0.05f, 0.05f)));
        if (Rand() % 200u == 0u) roll += 3.14159f;   // on its roof
        for (float &x : absorb) x = std::min(0.3f, std::max(-0.1f, x + Rnd(-0.02f, 0.02f)));
        float turn[9];
        Rotation(turn, yaw, pitch, roll);
        Compare(s, car, pos, turn, absorb, vel, kept);
        if (Rand() % 300u == 0u) {   // another job's car in the same lane
            pos[0] = 500.0f + Rnd(0.0f, room);
            pos[2] = 500.0f + Rnd(0.0f, room);
        }
    }
}

}  // namespace

int main() {
    static const float kSizes[] = {1.0f, 0.4f, 1.8f, 4.0f};
    std::vector<collide::CarShapes> cars;
    for (const float size : kSizes) cars.push_back(Car(size));
    const std::vector<CarShapesG> shapes = DeviceShapes(cars.data(), static_cast<std::uint32_t>(cars.size()));
    unsigned long long tooMany = 0u;
    for (int map = 0; map < 24; ++map) {
        const bool dense = map % 3 == 2;
        Scene s;
        Build(s, cars[0], dense);
        dev::NearKept kept;   // one lane's list through all the cars (another world's list must not be taken for this one's)
        for (const CarShapesG &car : shapes)
            for (int run = 0; run < 4; ++run) Drive(s, car, 500, dense ? 14.0f : 60.0f, kept);
    }
    tooMany = gCount[7];
    std::printf("%llu collisions, %llu contacts, %llu lists too long, %llu walks without room, %llu differ\n", gCalls, gContacts, tooMany, gLost, gWrong);
    if (gContacts < gCalls || tooMany == 0u || tooMany * 2u > gCalls || gLost * 10u > gCalls) {
        std::printf("FAIL the cars do not meet what they should\n");
        return 1;
    }
    if (gWrong != 0u) return 1;
    std::printf("PASS\n");
    return 0;
}
