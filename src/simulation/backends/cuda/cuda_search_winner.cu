// The kernel that drives a batch's best once more, for maps without scripts.
#include "simulation/backends/cuda/cuda_search_kernels.cuh"
#include "simulation/backends/cuda/cuda_search_winner.cuh"

namespace forevervalidator::simulation {

const void *CudaSearchWinnerKernel() { return KernelOf<WinnerCapture>(CaptureSearchWinnerStateKernel<false>); }

}  // namespace forevervalidator::simulation
