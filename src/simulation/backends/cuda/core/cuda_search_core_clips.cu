// The wide core (cuda_search_core_wide.cu) without conditions, programs and stunts: race clips on a plain search.
#define FOREVERVALIDATOR_CORE_WIDE 1
#define FOREVERVALIDATOR_CORE_CLIPS 1
#define nearlist nearlist_clips   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/cuda/core/cuda_search_core.cu"
