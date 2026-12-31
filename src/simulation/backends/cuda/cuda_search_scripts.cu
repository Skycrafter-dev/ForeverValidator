// The search's kernels for maps with scripts (cuda_script_kernels.h).
#define FOREVERVALIDATOR_CUDA_SCRIPT_KERNELS 1
#include "simulation/backends/cuda/cuda_search_simulation.cuh"
#include "simulation/backends/cuda/cuda_search_finish.cuh"
#include "simulation/backends/cuda/cuda_search_winner.cuh"

namespace forevervalidator::simulation {

const void *CudaScriptSearchKernel(bool stunts, bool eightOrderedEllipsoids) {
    constexpr auto Handling = CudaHandlingSpecialization::Generic;
    if (stunts) {
        return eightOrderedEllipsoids
                ? reinterpret_cast<const void *>(
                          SimulateSearchCandidatesKernel<
                                  CudaSearchStuntState, true, Handling, true,
                                  true>)
                : reinterpret_cast<const void *>(
                          SimulateSearchCandidatesKernel<
                                  CudaSearchStuntState, true, Handling, false,
                                  true>);
    }
    return eightOrderedEllipsoids
            ? reinterpret_cast<const void *>(
                      SimulateSearchCandidatesKernel<
                              CudaCandidatePhysicsState, false, Handling, true,
                              true>)
            : reinterpret_cast<const void *>(
                      SimulateSearchCandidatesKernel<
                              CudaCandidatePhysicsState, false, Handling, false,
                              true>);
}

const void *CudaScriptFinishKernel(bool eightOrderedEllipsoids) {
    return eightOrderedEllipsoids
            ? reinterpret_cast<const void *>(
                      RefineSearchFinishTimesKernel<
                              CudaCandidatePhysicsState, false, true, true>)
            : reinterpret_cast<const void *>(
                      RefineSearchFinishTimesKernel<
                              CudaCandidatePhysicsState, false, false, true>);
}

const void *CudaScriptWinnerKernel() {
    return reinterpret_cast<const void *>(CaptureSearchWinnerStateKernel<true>);
}

}  // namespace forevervalidator::simulation
