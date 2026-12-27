#ifndef FOREVERVALIDATOR_SIMULATION_BACKENDS_CUDA_CUDA_SCRIPT_KERNELS_H
#define FOREVERVALIDATOR_SIMULATION_BACKENDS_CUDA_CUDA_SCRIPT_KERNELS_H

namespace forevervalidator::simulation {

// The kernels for maps with scripts, as the runtime launches them. They are
// compiled apart from the others (cuda_search_scripts.cu and
// cuda_timeline_scripts.cu, the same sources as the kernels without scripts),
// with separable compilation: else ptxas gives each kernel its own copy of all
// that scripts can call, which takes it gigabytes.
const void *CudaScriptSearchKernel(bool stunts, bool eightOrderedEllipsoids);
const void *CudaScriptFinishKernel(bool eightOrderedEllipsoids);
const void *CudaScriptWinnerKernel();
const void *CudaScriptTimelineKernel();
const void *CudaScriptTimelineFinishKernel();

// `kernel` as the function that `Like` points to, for a launch.
template<typename Like>
Like CudaScriptKernelAs(const void *kernel) {
    return reinterpret_cast<Like>(const_cast<void *>(kernel));
}

}  // namespace forevervalidator::simulation

#endif
