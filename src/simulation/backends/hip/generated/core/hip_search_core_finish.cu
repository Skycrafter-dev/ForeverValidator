// Generated from src/simulation/backends/cuda/core/cuda_search_core_finish.cu by tools/hipify_backend.py. Do not edit.
// The plain core once more for finish times: it measures them itself (hip_search_core.cuh: MeasureFinish). Apart, so that the kernel of all other plain searches does not carry that.
#define FOREVERVALIDATOR_CORE_FINISHES 1
#define nearlist nearlist_finish   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/hip/generated/core/hip_search_core.cu"
