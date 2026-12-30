// Generated from src/simulation/backends/cuda/core/cuda_search_core_table.cu by tools/hipify_backend.py. Do not edit.
// The search's core kernel for plain searches whose map has a table (near_table.cuh): its cars find their contacts there and nowhere else. A car that comes to a block which nobody has filled stops before that tick, and goes on in a later launch.
// Apart from the kernel that has the lists: each is faster without the other's code, and the host takes one or the other for each launch.
#define FOREVERVALIDATOR_CORE_TABLE 1
#define FOREVERVALIDATOR_CORE_STEP 1
#define nearlist nearlist_table   // (names of its own: what is inline here is not what it is in the other file)
#include "simulation/backends/hip/generated/core/hip_search_core.cu"
