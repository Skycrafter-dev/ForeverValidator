// The wide core (cuda_search_core_wide.cu) without conditions, programs, stunts and race clips: cars other than Stadium's on a plain search.
#define FOREVERVALIDATOR_CORE_WIDE 1
#define FOREVERVALIDATOR_CORE_OTHERS 1
#define nearlist nearlist_cars   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/cuda/core/cuda_search_core.cu"
