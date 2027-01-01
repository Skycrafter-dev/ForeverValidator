// Generated from src/simulation/backends/cuda/core/cuda_search_core_judged_cars.cu by tools/hipify_backend.py. Do not edit.
// The core of hip_search_core_cars.cu (any car, no race clips, no blocks that move) once more, with conditions, programs and stunts as hip_search_core_judged.cu has them for Stadium's car.
#define FOREVERVALIDATOR_CORE_WIDE 1
#define FOREVERVALIDATOR_CORE_OTHERS 1
#define FOREVERVALIDATOR_CORE_JUDGED 1
#define nearlist nearlist_judged_cars   // (names of its own: what is inline here is not what it is in the other files)
#include "simulation/backends/hip/generated/core/hip_search_core.cu"
