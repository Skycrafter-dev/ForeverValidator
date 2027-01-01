// The core kernel of the search (cuda_search_core.cu), as the runtime launches it: the same sources as the present search
// kernel, compiled apart, so that all of the physics can be put into one straight kernel.
#ifndef FOREVERVALIDATOR_SIMULATION_BACKENDS_CUDA_CORE_CUDA_CORE_KERNEL_H
#define FOREVERVALIDATOR_SIMULATION_BACKENDS_CUDA_CORE_CUDA_CORE_KERNEL_H

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace forevervalidator::simulation {

const void *CudaCoreSearchKernel();
const void *CudaCoreTableSearchKernel();   // for a launch with a map table (near_table.cuh)
const void *CudaCoreCarsTableSearchKernel();   // the same for other cars
const void *CudaCoreClipsTableSearchKernel();   // and with race clips
const void *CudaCoreWideTableSearchKernel();   // and with conditions and programs
const void *CudaCoreWideSearchKernel();   // with conditions and programs, any car
const void *CudaCoreJudgedSearchKernel();   // with conditions and programs, for what the plain one drives
const void *CudaCoreJudgedTableSearchKernel();   // the same with a map table
const void *CudaCoreJudgedCarsSearchKernel();   // conditions, programs and stunts, any car, but no race clips and no blocks that move
const void *CudaCoreJudgedCarsTableSearchKernel();   // the same with a map table
const void *CudaCoreFinishSearchKernel();   // the plain one, and it measures finish times
const void *CudaCoreFinishTableSearchKernel();   // the same with a map table
const void *CudaCoreCarsSearchKernel();   // any car, but nothing else of the wide one
const void *CudaCoreClipsSearchKernel();   // race clips whose cars have room in the constants, but nothing else of the wide one
const void *CudaCoreScriptSearchKernel();   // the same for a map with scripts
const void *CudaCorePlainScriptSearchKernel();   // and without conditions and programs (RaceScriptPlan::looksClosely)
const void *CudaCorePlainScriptTableSearchKernel();   // the same with a map table
// Its constants (CoreConstants), in the order of the launches.
cudaError_t SetCudaCoreConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreTableConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreCarsTableConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreClipsTableConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreWideTableConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreWideConstants(const void *constants, std::size_t bytes);
// With blocks that move: where each of so many surfaces (nearlist::MovedSurface) is at each clock (CudaSceneSurfacePlace, a row of surfaces after the
// other), by the operations of the present kernel.
cudaError_t PlaceMovedSurfaces(const void *scene, const void *surfaces, std::uint32_t surfaceCount, std::uint32_t firstMs, std::uint32_t stepMs, std::uint32_t rows, void *places);
cudaError_t SetCudaCoreJudgedConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreJudgedTableConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreJudgedCarsConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreJudgedCarsTableConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreFinishConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreFinishTableConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreCarsConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreClipsConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCoreScriptConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCorePlainScriptConstants(const void *constants, std::size_t bytes);
cudaError_t SetCudaCorePlainScriptTableConstants(const void *constants, std::size_t bytes);

}  // namespace forevervalidator::simulation

#endif
