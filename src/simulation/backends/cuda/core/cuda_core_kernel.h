// The core kernel of the search (cuda_search_core.cu), as the runtime launches it: the same sources as the present search
// kernel, compiled apart, so that all of the physics can be put into one straight kernel.
#ifndef FOREVERVALIDATOR_SIMULATION_BACKENDS_CUDA_CORE_CUDA_CORE_KERNEL_H
#define FOREVERVALIDATOR_SIMULATION_BACKENDS_CUDA_CORE_CUDA_CORE_KERNEL_H

namespace forevervalidator::simulation {

const void *CudaCoreSearchKernel();

}  // namespace forevervalidator::simulation

#endif
