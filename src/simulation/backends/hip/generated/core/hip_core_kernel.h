// Generated from src/simulation/backends/cuda/core/cuda_core_kernel.h by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The core kernel of the search (hip_search_core.cu), as the runtime launches it: the same sources as the present search
// kernel, compiled apart, so that all of the physics can be put into one straight kernel.
#ifndef FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_CORE_HIP_CORE_KERNEL_H
#define FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_CORE_HIP_CORE_KERNEL_H

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace forevervalidator::simulation {

const void *HipCoreSearchKernel();
const void *HipCoreTableSearchKernel();   // for a launch with a map table (near_table.cuh)
const void *HipCoreCarsTableSearchKernel();   // the same for other cars
const void *HipCoreClipsTableSearchKernel();   // and with race clips
const void *HipCoreWideTableSearchKernel();   // and with conditions and programs
const void *HipCoreWideSearchKernel();   // with conditions and programs, any car
const void *HipCoreJudgedSearchKernel();   // with conditions and programs, for what the plain one drives
const void *HipCoreJudgedTableSearchKernel();   // the same with a map table
const void *HipCoreJudgedCarsSearchKernel();   // conditions, programs and stunts, any car, but no race clips and no blocks that move
const void *HipCoreJudgedCarsTableSearchKernel();   // the same with a map table
const void *HipCoreFinishSearchKernel();   // the plain one, and it measures finish times
const void *HipCoreFinishTableSearchKernel();   // the same with a map table
const void *HipCoreCarsSearchKernel();   // any car, but nothing else of the wide one
const void *HipCoreClipsSearchKernel();   // race clips whose cars have room in the constants, but nothing else of the wide one
const void *HipCoreScriptSearchKernel();   // the same for a map with scripts
const void *HipCorePlainScriptSearchKernel();   // and without conditions and programs (RaceScriptPlan::looksClosely)
const void *HipCorePlainScriptTableSearchKernel();   // the same with a map table
// Its constants (CoreConstants), in the order of the launches.
hipError_t SetHipCoreConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreTableConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreCarsTableConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreClipsTableConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreWideTableConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreWideConstants(const void *constants, std::size_t bytes);
// With blocks that move: where each of so many surfaces (nearlist::MovedSurface) is at each clock (HipSceneSurfacePlace, a row of surfaces after the
// other), by the operations of the present kernel.
hipError_t PlaceMovedSurfaces(const void *scene, const void *surfaces, std::uint32_t surfaceCount, std::uint32_t firstMs, std::uint32_t stepMs, std::uint32_t rows, void *places);
hipError_t SetHipCoreJudgedConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreJudgedTableConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreJudgedCarsConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreJudgedCarsTableConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreFinishConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreFinishTableConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreCarsConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreClipsConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCoreScriptConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCorePlainScriptConstants(const void *constants, std::size_t bytes);
hipError_t SetHipCorePlainScriptTableConstants(const void *constants, std::size_t bytes);

}  // namespace forevervalidator::simulation

#endif
