// Generated from src/simulation/backends/cuda/cuda_script_kernels.h by tools/hipify_backend.py. Do not edit.
#ifndef FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_HIP_SCRIPT_KERNELS_H
#define FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_HIP_SCRIPT_KERNELS_H

namespace forevervalidator::simulation {

// The kernels for maps with scripts, as the runtime launches them. They are
// compiled apart from the others (hip_search_scripts.cu and
// hip_timeline_scripts.cu, the same sources as the kernels without scripts),
// with separable compilation: else ptxas gives each kernel its own copy of all
// that scripts can call, which takes it gigabytes.
const void *HipScriptSearchKernel(bool stunts, bool eightOrderedEllipsoids);
const void *HipScriptFinishKernel(bool eightOrderedEllipsoids);
const void *HipScriptWinnerKernel();
const void *HipScriptTimelineKernel();
const void *HipScriptTimelineFinishKernel();

// `kernel` as the function that `Like` points to, for a launch.
template<typename Like>
Like HipScriptKernelAs(const void *kernel) {
    return reinterpret_cast<Like>(const_cast<void *>(kernel));
}

}  // namespace forevervalidator::simulation

#endif
