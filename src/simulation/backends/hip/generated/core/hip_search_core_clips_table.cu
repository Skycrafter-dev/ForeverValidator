// Generated from src/simulation/backends/cuda/core/cuda_search_core_clips_table.cu by tools/hipify_backend.py. Do not edit.
// The core of hip_search_core_clips.cu (race clips on a plain search) for maps that have a table: its cars find their contacts there and nowhere else (hip_search_core_table.cu).
#define FOREVERVALIDATOR_CORE_WIDE 1
#define FOREVERVALIDATOR_CORE_CLIPS 1
#define FOREVERVALIDATOR_CORE_TABLE 1
#define FOREVERVALIDATOR_CORE_STEP 1
#define nearlist nearlist_clips_table   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/hip/generated/core/hip_search_core.cu"
