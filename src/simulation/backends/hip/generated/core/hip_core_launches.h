// Generated from src/simulation/backends/cuda/core/cuda_core_launches.h by tools/hipify_backend.py. Do not edit.
// The kernels beside the core's own, which are in hip_core_launches.cu: those that order the cars between two launches (hip_car_order.cuh), and
// those that fill the map table (map_fill.cuh).
#ifndef FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_CORE_HIP_CORE_LAUNCHES_H
#define FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_CORE_HIP_CORE_LAUNCHES_H

#include "simulation/backends/hip/generated/core/hip_car_order.h"
#include "simulation/backends/hip/generated/core/map_fill_arguments.h"

namespace forevervalidator::simulation {
// (whether the card can run them safely: hip_scratch_guard.h)
bool CarOrderMayRun();
bool MapFillMayRun();
hipError_t LaunchMapFill(const nearlist::FillArguments &a);
hipError_t LaunchMapForget(std::uint32_t *bricks, std::uint32_t count);
}  // namespace forevervalidator::simulation

#endif
