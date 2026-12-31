// The kernel that measures the times of finishes, for maps without scripts.
#include "simulation/backends/cuda/cuda_search_kernels.cuh"
#include "simulation/backends/cuda/cuda_search_finish.cuh"

namespace forevervalidator::simulation {

const void *CudaSearchFinishKernel(bool eightOrderedEllipsoids) {
    return eightOrderedEllipsoids ? KernelOf<FinishRefinement>(RefineSearchFinishTimesKernel<CudaCandidatePhysicsState, false, true, false>)
                                  : KernelOf<FinishRefinement>(RefineSearchFinishTimesKernel<CudaCandidatePhysicsState, false, false, false>);
}

}  // namespace forevervalidator::simulation
