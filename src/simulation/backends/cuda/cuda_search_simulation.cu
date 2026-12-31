// The present kernel for maps without scripts.
#include "simulation/backends/cuda/cuda_search_kernels.cuh"
#include "simulation/backends/cuda/cuda_search_simulation.cuh"

namespace forevervalidator::simulation {
namespace {
template <typename State, bool Stunts, CudaHandlingSpecialization Handling>
const void *ForShapes(bool eightOrderedEllipsoids) {
    return eightOrderedEllipsoids ? reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<State, Stunts, Handling, true, false>)
                                  : reinterpret_cast<const void *>(SimulateSearchCandidatesKernel<State, Stunts, Handling, false, false>);
}
template <typename State, bool Stunts>
const void *ForHandling(bool gearedDriveWater, bool eightOrderedEllipsoids) {
    return gearedDriveWater ? ForShapes<State, Stunts, CudaHandlingSpecialization::GearedDriveWater>(eightOrderedEllipsoids)
                            : ForShapes<State, Stunts, CudaHandlingSpecialization::Generic>(eightOrderedEllipsoids);
}
}  // namespace

const void *CudaSearchSimulationKernel(bool stunts, bool gearedDriveWater, bool eightOrderedEllipsoids) {
    return stunts ? ForHandling<CudaSearchStuntState, true>(gearedDriveWater, eightOrderedEllipsoids)
                  : ForHandling<CudaCandidatePhysicsState, false>(gearedDriveWater, eightOrderedEllipsoids);
}

}  // namespace forevervalidator::simulation
