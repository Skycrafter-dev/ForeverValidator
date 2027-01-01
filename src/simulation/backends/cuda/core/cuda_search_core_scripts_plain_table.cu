// The core of cuda_search_core_scripts_plain.cu (maps with scripts, a plain search) for maps that have a table: its cars find their contacts there and nowhere else (cuda_search_core_table.cu).
// A car that waits for a block takes its tick back, what its scripts did in it as well.
#define FOREVERVALIDATOR_CORE_WIDE 1
#define FOREVERVALIDATOR_CORE_SCRIPTED 1
#define FOREVERVALIDATOR_CORE_OTHERS 1
#define FOREVERVALIDATOR_CORE_TABLE 1
#define FOREVERVALIDATOR_CORE_STEP 1
#define nearlist nearlist_scripts_plain_table   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/cuda/core/cuda_search_core.cu"
