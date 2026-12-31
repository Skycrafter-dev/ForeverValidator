// Generated from src/simulation/backends/cuda/core/cuda_search_core_judged.cu by tools/hipify_backend.py. Do not edit.
// The plain core once more, with conditions and programs as the target (hip_search_core.cuh: CoreJudges): Stadium's car on a map without race clips, stunts
// and scripts. The wide core does the same for all others, but carries what they need through every tick.
#define FOREVERVALIDATOR_CORE_JUDGED 1
#define nearlist nearlist_judged   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/hip/generated/core/hip_search_core.cu"
