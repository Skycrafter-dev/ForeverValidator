// Generated from src/simulation/backends/cuda/cuda_search_winner.cu by tools/hipify_backend.py. Do not edit.
// The kernel that drives a batch's best once more, for maps without scripts.
#include "simulation/backends/hip/generated/hip_search_kernels.cuh"
#include "simulation/backends/hip/generated/hip_search_winner.cuh"

namespace forevervalidator::simulation {

const void *HipSearchWinnerKernel() { return KernelOf<WinnerCapture>(CaptureSearchWinnerStateKernel<false>); }

}  // namespace forevervalidator::simulation
