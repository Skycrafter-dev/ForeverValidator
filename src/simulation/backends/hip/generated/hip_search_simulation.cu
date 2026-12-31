// Generated from src/simulation/backends/cuda/cuda_search_simulation.cu by tools/hipify_backend.py. Do not edit.
// The present kernel for maps without scripts.
#include "simulation/backends/hip/generated/hip_search_kernels.cuh"
#include "simulation/backends/hip/generated/hip_search_simulation.cuh"

namespace forevervalidator::simulation {
namespace {
template <typename State, bool Stunts, HipHandlingSpecialization Handling>
const void *ForShapes(bool eightOrderedEllipsoids) {
    return eightOrderedEllipsoids ? reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<State, Stunts, Handling, true, false>)
                                  : reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<State, Stunts, Handling, false, false>);
}
template <typename State, bool Stunts>
const void *ForHandling(bool gearedDriveWater, bool eightOrderedEllipsoids) {
    return gearedDriveWater ? ForShapes<State, Stunts, HipHandlingSpecialization::GearedDriveWater>(eightOrderedEllipsoids)
                            : ForShapes<State, Stunts, HipHandlingSpecialization::Generic>(eightOrderedEllipsoids);
}
}  // namespace

const void *HipSearchSimulationKernel(bool stunts, bool gearedDriveWater, bool eightOrderedEllipsoids) {
    return stunts ? ForHandling<HipSearchStuntState, true>(gearedDriveWater, eightOrderedEllipsoids)
                  : ForHandling<HipCandidatePhysicsState, false>(gearedDriveWater, eightOrderedEllipsoids);
}

}  // namespace forevervalidator::simulation
