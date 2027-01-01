// The core of cuda_search_core_wide.cu (conditions, programs of their own, stunts, any car) for maps that have a table: its cars find their contacts there and nowhere else (cuda_search_core_table.cu).
#define FOREVERVALIDATOR_CORE_WIDE 1
#define FOREVERVALIDATOR_CORE_TABLE 1
#define FOREVERVALIDATOR_CORE_STEP 1
#define FOREVERVALIDATOR_CORE_MOVES 1   // (it knows blocks that move: they are in no table)
#define nearlist nearlist_wide_table   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/cuda/core/cuda_search_core.cu"
