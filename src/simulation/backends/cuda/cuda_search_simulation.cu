// The present kernel for maps without scripts.
#include "simulation/backends/cuda/cuda_search_kernels.cuh"
#include "simulation/backends/cuda/cuda_search_simulation.cuh"

// (For NVIDIA each of the three kernels is compiled by itself, FOREVERVALIDATOR_SIMULATION_PART 1, 2 and 3: cuda_search_simulation_stadium.cu and
// cuda_search_simulation_stunts.cu are the other two. All in one file take ptxas 4 GB and up to five minutes; sharing their functions, compiled separately, they need up
// to half as much stack again: 230 MiB more on a card with 46,080 threads.)
#if !defined(FOREVERVALIDATOR_SIMULATION_PART)
#define FOREVERVALIDATOR_SIMULATION_PART 0
#endif

namespace forevervalidator::simulation {

const void *CudaStuntSimulationKernel();
const void *CudaStadiumSimulationKernel();

#if FOREVERVALIDATOR_SIMULATION_PART == 0 || FOREVERVALIDATOR_SIMULATION_PART == 1
// (Three, and not one for each car with and without stunts: the core drives nearly all of a search, and each of these is most of a minute to compile for every kind of card.)
const void *CudaSearchSimulationKernel(bool stunts, bool gearedDrive, bool eightOrderedEllipsoids) {
    if (stunts) return CudaStuntSimulationKernel();
    return gearedDrive && eightOrderedEllipsoids
            ? CudaStadiumSimulationKernel()
            : reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<CudaCandidatePhysicsState, false, CudaHandlingSpecialization::Generic, false, false>);
}
#endif
#if FOREVERVALIDATOR_SIMULATION_PART == 0 || FOREVERVALIDATOR_SIMULATION_PART == 2
const void *CudaStadiumSimulationKernel() {
    return reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<CudaCandidatePhysicsState, false, CudaHandlingSpecialization::GearedDriveWater, true, false>);
}
#endif
#if FOREVERVALIDATOR_SIMULATION_PART == 0 || FOREVERVALIDATOR_SIMULATION_PART == 3
const void *CudaStuntSimulationKernel() {
    return reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<CudaSearchStuntState, true, CudaHandlingSpecialization::Generic, false, false>);
}
#endif

}  // namespace forevervalidator::simulation
