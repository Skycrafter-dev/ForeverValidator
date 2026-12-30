// Twin GPU engine: the substep's large stages as separate device functions, each in its own translation unit
// (separable compilation): forces + integration (tw_gpu_k_forces.cu), C's collision (tw_gpu_k_detect.cu) and
// the response (tw_gpu_k_respond.cu). Together in one module the kernel does not compile in 10 GB of host
// memory (ptxas); alone each takes one to a few GB.
#ifndef TW_GPU_STAGES_CUH
#define TW_GPU_STAGES_CUH

#include "forces_io.h"
#include "response.h"
#include "tw_gpu.h"
#include "tw_state.h"
#include "vec3.h"

namespace tw::model {
struct CarForceConsts;
struct MovingBlocks;
struct WaterZone;
}  // namespace tw::model
namespace tw::race {
struct TwRaceEvents;
struct TwRaceMap;
}

namespace tw::gpu {
struct CarShapesG;
}

namespace tw::gpu::dev {

struct DevWorld;
struct NearKept;

// CarForces, then CarIntegrateR with the force stage's pose rotation (TwinStages::Forces + Integrate, fv policy).
__device__ void ForcesIntegrate(const model::CarForceConsts &k, const model::WaterZone *water, const race::TwRaceMap &race, model::TwinState &s,
                                const model::CarTickIn &in, float h, model::CarForceOut &f);
// ... on a map whose clips change nothing but the car's setup and size (model::OnlySetups)
__device__ void ForcesIntegrateSetups(const model::CarForceConsts &k, const model::WaterZone *water, const race::TwRaceMap &race, model::TwinState &s,
                                      const model::CarTickIn &in, float h, model::CarForceOut &f);
// ... of a car whose fake texture is not in its numbers (scripts change these)
__device__ void ForcesIntegrateOf(const model::CarForceConsts &k, const std::uint8_t *fakeTexture, const model::WaterZone *water,
                                  const race::TwRaceMap &race, model::TwinState &s, const model::CarTickIn &in, float h, model::CarForceOut &f);
// RespondR (TwinStages::Respond).
__device__ void Respond(const model::CarForceConsts &k, model::TwinState &s, const model::M3 &R, const model::M3 &Rw, const model::RespContact *c,
                        int n, model::RespTick &tick, model::RespOut &out);
// C's collision at a car pose, R the body's rotation matrix (tw_gpu_collide.cuh Detect).
__device__ void DetectAt(const DevWorld &w, const float pos[3], const model::M3 &R, const float absorb[4], GpuContacts &out);
// ... for the shapes of a car of another size (DevPacks::shapes)
__device__ void DetectSized(const DevWorld &w, const CarShapesG &car, const float pos[3], const model::M3 &R, const float absorb[4],
                            GpuContacts &out);
// ... none of which is a sphere
__device__ void DetectScaled(const DevWorld &w, const CarShapesG &car, const float pos[3], const model::M3 &R, const float absorb[4],
                             GpuContacts &out);
// ... with the lane's kept list of the triangles around it (tw_gpu_near.cuh)
__device__ void DetectScaledKept(const DevWorld &w, const CarShapesG &car, const float pos[3], const model::M3 &R, const float absorb[4],
                                 const float vel[3], NearKept &kept, GpuContacts &out);
// ... of a map with blocks that move, with them (tw_gpu_k_moving.cu). False: none is near, `out` not written.
__device__ bool DetectMoving(const DevWorld &w, const model::MovingBlocks &blocks, const CarShapesG &car, const model::TwinState &s, const model::M3 &R,
                             GpuContacts &out);
// The moving race triggers that touch the car as a tick begins (TwinStages::MeetTriggers); what the search for them lost.
__device__ std::uint32_t MeetMovingTriggers(const model::MovingBlocks &blocks, const CarShapesG &car, const race::TwRaceMap &race, model::TwinState &s,
                                            const model::M3 &R, race::TwRaceEvents &ev);

}  // namespace tw::gpu::dev

#endif
