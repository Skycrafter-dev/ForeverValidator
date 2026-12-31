// The core of cuda_search_core_finish.cu (finish times) for maps that have a table: its cars find their contacts there and nowhere else (cuda_search_core_table.cu).
#define FOREVERVALIDATOR_CORE_FINISHES 1
#define FOREVERVALIDATOR_CORE_TABLE 1
#define FOREVERVALIDATOR_CORE_STEP 1
#define nearlist nearlist_finish_table   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/cuda/core/cuda_search_core.cu"
