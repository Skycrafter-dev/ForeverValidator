// Generated from src/simulation/backends/cuda/core/cuda_search_core_scripts_plain.cu by tools/hipify_backend.py. Do not edit.
// The core for maps with scripts (hip_search_core_scripts.cu) without conditions and programs, for scripts that look at nothing of the car that the core does not keep.
#define FOREVERVALIDATOR_CORE_WIDE 1
#define FOREVERVALIDATOR_CORE_SCRIPTED 1
#define FOREVERVALIDATOR_CORE_OTHERS 1
#define nearlist nearlist_scripts_plain   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/hip/generated/core/hip_search_core.cu"
