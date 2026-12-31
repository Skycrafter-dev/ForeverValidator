// Generated from src/simulation/backends/cuda/cuda_search_scripts.cu by tools/hipify_backend.py. Do not edit.
// The search's kernels for maps with scripts (hip_script_kernels.h).
#define FOREVERVALIDATOR_HIP_SCRIPT_KERNELS 1
#include "simulation/backends/hip/generated/hip_search_simulation.cuh"
#include "simulation/backends/hip/generated/hip_search_finish.cuh"
#include "simulation/backends/hip/generated/hip_search_winner.cuh"

namespace forevervalidator::simulation {

const void *HipScriptSearchKernel(bool stunts, bool eightOrderedEllipsoids) {
    constexpr auto Handling = HipHandlingSpecialization::Generic;
    if (stunts) {
        return eightOrderedEllipsoids
                ? reinterpret_cast<const void *>(
                          SimulateSearchCandidatesKernel<
                                  HipSearchStuntState, true, Handling, true,
                                  true>)
                : reinterpret_cast<const void *>(
                          SimulateSearchCandidatesKernel<
                                  HipSearchStuntState, true, Handling, false,
                                  true>);
    }
    return eightOrderedEllipsoids
            ? reinterpret_cast<const void *>(
                      SimulateSearchCandidatesKernel<
                              HipCandidatePhysicsState, false, Handling, true,
                              true>)
            : reinterpret_cast<const void *>(
                      SimulateSearchCandidatesKernel<
                              HipCandidatePhysicsState, false, Handling, false,
                              true>);
}

const void *HipScriptFinishKernel(bool eightOrderedEllipsoids) {
    return eightOrderedEllipsoids
            ? reinterpret_cast<const void *>(
                      RefineSearchFinishTimesKernel<
                              HipCandidatePhysicsState, false, true, true>)
            : reinterpret_cast<const void *>(
                      RefineSearchFinishTimesKernel<
                              HipCandidatePhysicsState, false, false, true>);
}

const void *HipScriptWinnerKernel() {
    return reinterpret_cast<const void *>(CaptureSearchWinnerStateKernel<true>);
}

}  // namespace forevervalidator::simulation
