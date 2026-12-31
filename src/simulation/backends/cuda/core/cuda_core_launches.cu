// The core's launches beside its kernels (cuda_core_launches.h).
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "simulation/backends/cuda/core/cuda_core_launches.h"
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__)
#include "simulation/backends/hip/hip_core_adapter.h"
#endif
#include "simulation/backends/cuda/core/cuda_car_order.cuh"
#include "simulation/backends/cuda/core/map_fill.cuh"

namespace forevervalidator::simulation {

cudaError_t LaunchMapFill(const nearlist::FillArguments &a) {
    const auto names = &nearlist::FillNamesOf<nearlist::FewCandidates, 1u>, crowded = &nearlist::FillNamesOf<nearlist::MostCandidates, nearlist::CrowdedParts>;
    if (a.crowded < a.blocks) names<<<a.blocks, nearlist::FillThreads>>>(a);
    if (a.crowded != 0u) crowded<<<a.blocks * nearlist::CrowdedParts, nearlist::FillThreads>>>(a);
    nearlist::FillLists<<<(a.slotMask + 64u) / 64u, 64u>>>(a);
    nearlist::FillCells<<<a.blocks, nearlist::FillThreads>>>(a);
    return cudaGetLastError();
}
cudaError_t LaunchMapForget(std::uint32_t *bricks, std::uint32_t count) {
    nearlist::FillForget<<<std::min((count - 1u) / nearlist::FillThreads + 1u, 1024u), nearlist::FillThreads>>>(bricks, count);
    return cudaGetLastError();
}
#if defined(__HIP_PLATFORM_AMD__)
bool CarOrderMayRun() {
    using namespace cuda::carorder;
#define K(kernel) {"order of the cars", reinterpret_cast<const void *>(&kernel)}
    return hip_scratch::Safe({K(AgainKernel), K(BoxKernel), K(TicksKernel), K(LastKernel), K(CountKernel), K(SumKernel), K(MiddleKernel),
                              K(FirstsKernel), K(PlaceKernel), K(LeftKernel)}, nullptr);
#undef K
}
bool MapFillMayRun() {
    const auto names = &nearlist::FillNamesOf<nearlist::FewCandidates, 1u>, crowded = &nearlist::FillNamesOf<nearlist::MostCandidates, nearlist::CrowdedParts>;
#define K(kernel) {"map table", reinterpret_cast<const void *>(kernel)}
    return hip_scratch::Safe({K(names), K(crowded), K(&nearlist::FillLists), K(&nearlist::FillCells), K(&nearlist::FillForget)}, nullptr);
#undef K
}
#else
bool CarOrderMayRun() { return true; }
bool MapFillMayRun() { return true; }
#endif

}  // namespace forevervalidator::simulation
