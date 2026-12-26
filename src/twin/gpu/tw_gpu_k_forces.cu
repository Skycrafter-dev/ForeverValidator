// Twin GPU engine: forces + integration (tw_gpu_stages.cuh).
#include "car_force_consts.h"
#include "forces.h"
#include "tw_gpu_stages.cuh"
#include "tw_race.h"

namespace tw::gpu::dev {

__device__ void ForcesIntegrate(const model::CarForceConsts &k, const model::WaterZone *water, const race::TwRaceMap &race, model::TwinState &s,
                                const model::CarTickIn &in, float h, model::CarForceOut &f) {
    model::CarForcesR(k, water, s, in, h, f, race::TwBodyRot(race, s));
    model::M3 R;
    std::memcpy(&R, f.poseRot, sizeof R);
    const std::uint32_t placed = race::TwPlacedRotNext(s);
    model::CarIntegrateR(k, s, f, h, R);
    s.placedRot = placed;
}

}  // namespace tw::gpu::dev
