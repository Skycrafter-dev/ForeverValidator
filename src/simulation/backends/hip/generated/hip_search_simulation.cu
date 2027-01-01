// Generated from src/simulation/backends/cuda/cuda_search_simulation.cu by tools/hipify_backend.py. Do not edit.
// The present kernel for maps without scripts.
#include "simulation/backends/hip/generated/hip_search_kernels.cuh"
#include "simulation/backends/hip/generated/hip_search_simulation.cuh"

namespace forevervalidator::simulation {

// (Three, and not one for each car with and without stunts: the core drives nearly all of a search, and each of these is most of a minute to compile for every kind of card.)
const void *HipSearchSimulationKernel(bool stunts, bool gearedDrive, bool eightOrderedEllipsoids) {
    if (stunts) return reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<HipSearchStuntState, true, HipHandlingSpecialization::Generic, false, false>);
    return gearedDrive && eightOrderedEllipsoids
            ? reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<HipCandidatePhysicsState, false, HipHandlingSpecialization::GearedDriveWater, true, false>)
            : reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<HipCandidatePhysicsState, false, HipHandlingSpecialization::Generic, false, false>);
}

}  // namespace forevervalidator::simulation
