// The kernels beside the core's own, which are in cuda_core_launches.cu: those that order the cars between two launches (cuda_car_order.cuh), and
// those that fill the map table (map_fill.cuh).
#ifndef FOREVERVALIDATOR_SIMULATION_BACKENDS_CUDA_CORE_CUDA_CORE_LAUNCHES_H
#define FOREVERVALIDATOR_SIMULATION_BACKENDS_CUDA_CORE_CUDA_CORE_LAUNCHES_H

#include "simulation/backends/cuda/core/cuda_car_order.h"
#include "simulation/backends/cuda/core/map_fill_arguments.h"

namespace forevervalidator::simulation {
// (whether the card can run them safely: hip_scratch_guard.h)
bool CarOrderMayRun();
bool MapFillMayRun();
cudaError_t LaunchMapFill(const nearlist::FillArguments &a);
cudaError_t LaunchMapForget(std::uint32_t *bricks, std::uint32_t count);
}  // namespace forevervalidator::simulation

#endif
