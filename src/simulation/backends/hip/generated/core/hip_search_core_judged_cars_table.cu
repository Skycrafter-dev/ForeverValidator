// Generated from src/simulation/backends/cuda/core/cuda_search_core_judged_cars_table.cu by tools/hipify_backend.py. Do not edit.
// The core of hip_search_core_judged_cars.cu for maps that have a table: its cars find their contacts there and nowhere else (hip_search_core_table.cu).
#define FOREVERVALIDATOR_CORE_WIDE 1
#define FOREVERVALIDATOR_CORE_OTHERS 1
#define FOREVERVALIDATOR_CORE_JUDGED 1
#define FOREVERVALIDATOR_CORE_TABLE 1
#define FOREVERVALIDATOR_CORE_STEP 1
#define nearlist nearlist_judged_cars_table   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/hip/generated/core/hip_search_core.cu"
