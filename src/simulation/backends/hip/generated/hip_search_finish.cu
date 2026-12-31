// Generated from src/simulation/backends/cuda/cuda_search_finish.cu by tools/hipify_backend.py. Do not edit.
// The kernel that measures the times of finishes, for maps without scripts.
#include "simulation/backends/hip/generated/hip_search_kernels.cuh"
#include "simulation/backends/hip/generated/hip_search_finish.cuh"

namespace forevervalidator::simulation {

const void *HipSearchFinishKernel(bool eightOrderedEllipsoids) {
    return eightOrderedEllipsoids ? KernelOf<FinishRefinement>(RefineSearchFinishTimesKernel<HipCandidatePhysicsState, false, true, false>)
                                  : KernelOf<FinishRefinement>(RefineSearchFinishTimesKernel<HipCandidatePhysicsState, false, false, false>);
}

}  // namespace forevervalidator::simulation
