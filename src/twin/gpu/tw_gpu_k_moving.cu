// Twin GPU engine: the collision on a map with blocks that move (collide/tw_moving_collide.h), and the race triggers that
// look for the car as a tick begins. Its own module, called on such maps only (tw_gpu_tick.cuh).
#include "tw_gpu_collide.cuh"

#if defined(__HIPCC__)
#include "../../simulation/backends/hip/generated/hip_exact_math.cuh"
#else
#include "../../simulation/backends/cuda/cuda_exact_math.cuh"
#endif
#include "race_clip_cars.h"
#include "tw_gpu_stages.cuh"
#include "tw_moving_collide.h"

namespace tw::gpu::dev {
namespace {

namespace moving = tw::collide::moving;
#if defined(__HIPCC__)
namespace fvmath = forevervalidator::simulation::hip::exact;
#else
namespace fvmath = forevervalidator::simulation::cuda::exact;
#endif

constexpr int kNear = 24;       // surfaces near a car (more: GpuContacts::rawLost)
constexpr int kPending = 64;    // contacts of one shape that are not faces (likewise)

struct MotionMath {   // FV's (cuda_collision.cuh)
    __device__ static float Sin(float value) { return fvmath::Sin(value); }
    __device__ static float Cos(float value) { return fvmath::Cos(value); }
    __device__ static float Divide(float above, float below) { return fvmath::Divide(above, below); }
    __device__ static float FromDouble(double value) { return fvmath::FromDouble(value); }
    __device__ static float FromUnsignedInteger(std::uint32_t value) { return fvmath::FromUnsignedInteger(value); }
    __device__ static std::uint32_t TruncateToUint32Modulo(float value) { return fvmath::TruncateToUint32Modulo(value); }
};

}  // namespace

__device__ GmIso4 MovedBlockLocation(const tmunlimiter_motion::Keys &motion, const GmIso4 &placed, std::uint32_t clockMs) {
    return tmunlimiter_motion::MovedLocation<MotionMath>(motion, placed, clockMs);
}

namespace {

struct Locate {
    __device__ GmIso4 operator()(const model::MovingBlocks &blocks, std::uint32_t mover, std::uint32_t clockMs) const {
        const model::BlockMover &m = blocks.movers[mover];
        return MovedBlockLocation({blocks.keys + m.firstKey, m.keyCount, m.wave}, m.blockLocation, clockMs);
    }
};

// The package's triangles, for moving::Detect: a source is an instance, a triangle its rank.
struct Still {
    const DevWorld &w;

    __device__ I3 Mesh(std::uint32_t instance) const { return IsoOf(w.iso + 12u * instance); }
    __device__ void Get(std::uint32_t, std::uint32_t rank, moving::Corners &corners) const {
        const RankN &r = w.rankN[rank];
        for (int i = 0; i < 9; ++i) corners.v[i] = r.v[i];
        for (int i = 0; i < 3; ++i) corners.n[i] = w.normals != nullptr ? w.normals[3u * (r.modelTri & ~kRankAxes) + i] : 0.0f;
    }
    __device__ moving::Record RecordOf(std::uint32_t, std::uint32_t rank) const {
        const OutRecG &r = w.outRec[w.rankN[rank].tri];
        return {{r.peerZ[0], r.peerZ[1], r.peerZ[2]}, r.peerId, r.material, r.flags};
    }

    // the FV-ordered tree (from node 0), whose leaves come in rank order
    class Walk {
    public:
        __device__ Walk(const DevWorld &w, const moving::Shape &shape) : w_(w) {
            for (int a = 0; a < 3; ++a) {
                box_.lo[a] = shape.box.lo[a];
                box_.hi[a] = shape.box.hi[a];
            }
            stack_[0] = 0u;
        }
        __device__ bool Next(std::uint32_t before, std::uint32_t *source, std::uint32_t *tri) {
            for (;;) {
                while (mask_ != 0u) {
                    const std::uint32_t rank = first_ + static_cast<std::uint32_t>(__ffs(mask_) - 1);
                    if (rank >= before) return false;
                    mask_ &= mask_ - 1u;
                    if (!OverlapBox(w_.rankBox[rank], box_)) continue;
                    *source = w_.rankN[rank].instance;
                    *tri = rank;
                    return true;
                }
                if (depth_ == 0) return false;
                std::uint32_t first;
                bool leaf;
                unsigned hits = QuantMask(w_.qnodes[stack_[--depth_]], box_, &first, &leaf);
                if (leaf) {
                    first_ = first;
                    mask_ = hits;
                    continue;
                }
                for (; hits != 0u; hits &= ~(1u << (31 - __clz(hits)))) stack_[depth_++] = first + static_cast<std::uint32_t>(31 - __clz(hits));
            }
        }

    private:
        const DevWorld &w_;
        Box box_;
        std::uint32_t stack_[kStack], first_ = 0u;
        unsigned mask_ = 0u;
        int depth_ = 1;
    };
    __device__ Walk Of(const moving::Shape &shape) const { return Walk(w, shape); }
};

__device__ __noinline__ int FindNear(const model::MovingBlocks &blocks, const CarShapesG &car, const model::TwinState &s, const model::M3 &R,
                                     bool onlyTriggers, moving::Shape shapes[8], moving::Near near[kNear], std::uint32_t *lost) {
    const I3 carIso{L::M3<float>{{V3{R.c0.x, R.c0.y, R.c0.z}, V3{R.c1.x, R.c1.y, R.c1.z}, V3{R.c2.x, R.c2.y, R.c2.z}}}, V3{s.pos[0], s.pos[1], s.pos[2]}};
    moving::Box all{};
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        bool ok = true;
        shapes[k].world = ShapePose(car, carIso, s.absorb, k);
        const Box box = ShapeBoxT<false>(car, k, shapes[k].world, ok);
        shapes[k].rad = V3{car.rad[k][0], car.rad[k][1], car.rad[k][2]};
        shapes[k].sphere = car.sphere[k];
        shapes[k].irad = V3{car.irad[k][0], car.irad[k][1], car.irad[k][2]};
        for (int a = 0; a < 3; ++a) {
            shapes[k].box.lo[a] = box.lo[a];
            shapes[k].box.hi[a] = box.hi[a];
            all.lo[a] = k == 0 ? box.lo[a] : fminf(all.lo[a], box.lo[a]);
            all.hi[a] = k == 0 ? box.hi[a] : fmaxf(all.hi[a], box.hi[a]);
        }
    }
    return moving::FindNear(blocks, s.raceClips, onlyTriggers, all, Locate{}, near, kNear, lost);
}

}  // namespace

__device__ bool DetectMoving(const DevWorld &w, const model::MovingBlocks &blocks, const CarShapesG &car, const model::TwinState &s, const model::M3 &R,
                             GpuContacts &out) {
    moving::Shape shapes[8];
    moving::Near near[kNear];
    std::uint32_t lost = 0u;
    const int count = FindNear(blocks, car, s, R, false, shapes, near, &lost);
    if (count == 0) return false;
    moving::Detect<kPending>(blocks, near, count, shapes, Still{w}, &out, &lost);
    out.rawLost = lost;
    return true;
}

__device__ std::uint32_t MeetMovingTriggers(const model::MovingBlocks &blocks, const CarShapesG &car, const race::TwRaceMap &race, model::TwinState &s,
                                            const model::M3 &R, race::TwRaceEvents &ev) {
    s.raceClips.meetsMovingTriggers = model::MeetsTriggers(s.vel) ? 1u : 0u;
    moving::Shape shapes[8];
    moving::Near near[kNear];
    std::uint32_t lost = 0u;
    const int count = FindNear(blocks, car, s, R, true, shapes, near, &lost);
    moving::MeetTriggers(blocks, near, count, shapes, [&](std::uint32_t trigger) {
        const race::TwTriggerHit hit{static_cast<std::uint16_t>(trigger), 0u, 0u};
        race::TwRaceOnTriggerHits(race, s, &hit, 1u, ev);
    });
    return lost;
}

}  // namespace tw::gpu::dev
