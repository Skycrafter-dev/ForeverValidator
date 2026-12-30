// Generated from src/simulation/backends/cuda/core/cuda_search_core_wide.cu by tools/hipify_backend.py. Do not edit.
// The search's core kernel once more, for searches with conditions or programs of their own and for cars other than Stadium's
// (hip_search_core.cuh: CoreWide). Apart, so that the plain search's kernel stays small.
#define FOREVERVALIDATOR_CORE_WIDE 1
#define nearlist nearlist_wide   // (names of its own: what is inline here is not what it is in the other file)
#include "simulation/backends/hip/generated/core/hip_search_core.cu"
