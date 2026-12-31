// The plain core once more for finish times: it measures them itself (cuda_search_core.cuh: MeasureFinish). Apart, so that the kernel of all other plain searches does not carry that.
#define FOREVERVALIDATOR_CORE_FINISHES 1
#define nearlist nearlist_finish   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/cuda/core/cuda_search_core.cu"
