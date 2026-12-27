// Twin GPU engine: the collision on a map with blocks that move (collide/tw_moving_collide.h), and the race triggers that
// look for the car as a tick begins. Its own module, called on such maps only (tw_gpu_tick.cuh).
#include "tw_gpu_collide.cuh"

#if defined(__HIPCC__)
#include "../../simulation/backends/hip/generated/hip_exact_math.cuh"
#else
#include "../../simulation/backends/cuda/cuda_exact_math.cuh"
#endif
#include "race_clip_cars.h"
#include "tw_gpu_moving.cuh"

namespace tw::gpu::dev {
namespace {

#if defined(__HIPCC__)
namespace fvmath = forevervalidator::simulation::hip::exact;
#else
namespace fvmath = forevervalidator::simulation::cuda::exact;
#endif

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

__device__ bool DetectMoving(const DevWorld &w, const model::MovingBlocks &blocks, const CarShapesG &car, const model::TwinState &s, const model::M3 &R,
                             GpuContacts &out) {
    moving::Shape shapes[8];
    moving::Near near[kNear];
    std::uint32_t lost = 0u;
    const int count = FindNear(blocks, car, s, R, false, shapes, near, &lost);
    if (count == 0) return false;
    moving::Detect<kPending>(blocks, near, count, shapes, Still<>{w}, &out, &lost);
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
