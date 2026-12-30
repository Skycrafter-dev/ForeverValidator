// The wide core (cuda_search_core_wide.cu) for maps with scripts (cuda_core_scripts.cuh).
#define FOREVERVALIDATOR_CORE_WIDE 1
#define FOREVERVALIDATOR_CORE_SCRIPTED 1
#define FOREVERVALIDATOR_CORE_PLAIN_TARGET 1
#define nearlist nearlist_scripts   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/cuda/core/cuda_search_core.cu"
