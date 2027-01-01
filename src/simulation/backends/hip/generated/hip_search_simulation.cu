// Generated from src/simulation/backends/cuda/cuda_search_simulation.cu by tools/hipify_backend.py. Do not edit.
// The present kernel for maps without scripts.
#include "simulation/backends/hip/generated/hip_search_kernels.cuh"
#include "simulation/backends/hip/generated/hip_search_simulation.cuh"

// (For NVIDIA each of the three kernels is compiled by itself, FOREVERVALIDATOR_SIMULATION_PART 1, 2 and 3: hip_search_simulation_stadium.cu and
// hip_search_simulation_stunts.cu are the other two. All in one file take ptxas 4 GB and up to five minutes; sharing their functions, compiled separately, they need up
// to half as much stack again: 230 MiB more on a card with 46,080 threads.)
#if !defined(FOREVERVALIDATOR_SIMULATION_PART)
#define FOREVERVALIDATOR_SIMULATION_PART 0
#endif

namespace forevervalidator::simulation {

const void *HipStuntSimulationKernel();
const void *HipStadiumSimulationKernel();

#if FOREVERVALIDATOR_SIMULATION_PART == 0 || FOREVERVALIDATOR_SIMULATION_PART == 1
// (Three, and not one for each car with and without stunts: the core drives nearly all of a search, and each of these is most of a minute to compile for every kind of card.)
const void *HipSearchSimulationKernel(bool stunts, bool gearedDrive, bool eightOrderedEllipsoids) {
    if (stunts) return HipStuntSimulationKernel();
    return gearedDrive && eightOrderedEllipsoids
            ? HipStadiumSimulationKernel()
            : reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<HipCandidatePhysicsState, false, HipHandlingSpecialization::Generic, false, false>);
}
#endif
#if FOREVERVALIDATOR_SIMULATION_PART == 0 || FOREVERVALIDATOR_SIMULATION_PART == 2
const void *HipStadiumSimulationKernel() {
    return reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<HipCandidatePhysicsState, false, HipHandlingSpecialization::GearedDriveWater, true, false>);
}
#endif
#if FOREVERVALIDATOR_SIMULATION_PART == 0 || FOREVERVALIDATOR_SIMULATION_PART == 3
const void *HipStuntSimulationKernel() {
    return reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<HipSearchStuntState, true, HipHandlingSpecialization::Generic, false, false>);
}
#endif

}  // namespace forevervalidator::simulation
