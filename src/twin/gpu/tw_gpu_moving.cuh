// Twin GPU engine: the car among the blocks that move (collide/tw_moving_collide.h), for the modules that look for them.
#ifndef TW_GPU_MOVING_CUH
#define TW_GPU_MOVING_CUH

#include "tw_gpu_collide.cuh"

#include "tw_gpu_stages.cuh"
#include "tw_moving_collide.h"

namespace tw::gpu::dev {

// A block's place at a clock (tw_gpu_k_moving.cu).
__device__ GmIso4 MovedBlockLocation(const tmunlimiter_motion::Keys &motion, const GmIso4 &placed, std::uint32_t clockMs);

namespace {

namespace moving = tw::collide::moving;
constexpr int kNear = 24;       // surfaces near a car (more: GpuContacts::rawLost)
constexpr int kPending = 64;    // contacts of one shape that are not faces (likewise)

struct Locate {
    __device__ GmIso4 operator()(const model::MovingBlocks &blocks, std::uint32_t mover, std::uint32_t clockMs) const {
        const model::BlockMover &m = blocks.movers[mover];
        return MovedBlockLocation({blocks.keys + m.firstKey, m.keyCount, m.wave}, m.blockLocation, clockMs);
    }
};

// No block is taken away: Still's Gone for every map but those whose scripts do that.
struct NoneGone {
    static constexpr bool kChanges = false;
};
// The package's triangles, for moving::Detect: a source is an instance, a triangle its rank. gone(record): a script took the
// triangle's block away.
template <class Gone = NoneGone>
struct Still {
    const DevWorld &w;
    Gone gone{};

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
        __device__ Walk(const DevWorld &w, const Gone &gone, const moving::Shape &shape) : w_(w), gone_(gone) {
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
                    if constexpr (Gone::kChanges)
                        if (gone_(w_.outRec[w_.rankN[rank].tri])) continue;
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
        const Gone &gone_;
        Box box_;
        std::uint32_t stack_[kStack], first_ = 0u;
        unsigned mask_ = 0u;
        int depth_ = 1;
    };
    __device__ Walk Of(const moving::Shape &shape) const { return Walk(w, gone, shape); }
};

template <class Places = moving::AsMade>
__device__ __noinline__ int FindNear(const model::MovingBlocks &blocks, const CarShapesG &car, const model::TwinState &s, const model::M3 &R,
                                     bool onlyTriggers, moving::Shape shapes[8], moving::Near near[kNear], std::uint32_t *lost,
                                     const Places &places = Places{}) {
    const I3 carIso{L::M3<float>{{V3{R.c0.x, R.c0.y, R.c0.z}, V3{R.c1.x, R.c1.y, R.c1.z}, V3{R.c2.x, R.c2.y, R.c2.z}}}, V3{s.pos[0], s.pos[1], s.pos[2]}};
    moving::Box all{};
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        bool ok = true;
        shapes[k].world = ShapePose<Hang::Any>(car, carIso, s.absorb, k);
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
    return moving::FindNear(blocks, s.raceClips, onlyTriggers, all, Locate{}, near, kNear, lost, places);
}

}  // namespace
}  // namespace tw::gpu::dev

#endif
