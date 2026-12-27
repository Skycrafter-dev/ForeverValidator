// Twin GPU engine: forces + integration (tw_gpu_stages.cuh).
#include "car_force_consts.h"
#include "forces.h"
#include "tw_gpu_stages.cuh"
#include "tw_race.h"

namespace tw::gpu::dev {

namespace {

template <bool kOnlySetups>
__device__ __forceinline__ void ForcesIntegrateT(const model::CarForceConsts &k, const model::WaterZone *water, const race::TwRaceMap &race, model::TwinState &s,
                                                 const model::CarTickIn &in, float h, model::CarForceOut &f,
                                                 const std::uint8_t *fakeTexture = nullptr) {
    model::CarForcesR(k, water, s, in, h, f, race::TwBodyRot(race, s), fakeTexture, true, kOnlySetups);
    model::M3 R;
    std::memcpy(&R, f.poseRot, sizeof R);
    const std::uint32_t placed = race::TwPlacedRotNext(s);
    model::CarIntegrateR(k, s, f, h, R);
    s.placedRot = placed;
}

}  // namespace

__device__ void ForcesIntegrate(const model::CarForceConsts &k, const model::WaterZone *water, const race::TwRaceMap &race, model::TwinState &s,
                                const model::CarTickIn &in, float h, model::CarForceOut &f) {
    ForcesIntegrateT<false>(k, water, race, s, in, h, f);
}
__device__ void ForcesIntegrateSetups(const model::CarForceConsts &k, const model::WaterZone *water, const race::TwRaceMap &race, model::TwinState &s,
                                      const model::CarTickIn &in, float h, model::CarForceOut &f) {
    ForcesIntegrateT<true>(k, water, race, s, in, h, f);
}
__device__ void ForcesIntegrateOf(const model::CarForceConsts &k, const std::uint8_t *fakeTexture, const model::WaterZone *water,
                                  const race::TwRaceMap &race, model::TwinState &s, const model::CarTickIn &in, float h, model::CarForceOut &f) {
    ForcesIntegrateT<false>(k, water, race, s, in, h, f, fakeTexture);
}

}  // namespace tw::gpu::dev
