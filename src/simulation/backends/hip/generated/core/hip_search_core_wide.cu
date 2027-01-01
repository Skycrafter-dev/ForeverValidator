// Generated from src/simulation/backends/cuda/core/cuda_search_core_wide.cu by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The search's core kernel once more, for searches with conditions or programs of their own and for cars other than Stadium's
// (hip_search_core.cuh: CoreWide). Apart, so that the plain search's kernel stays small.
#define FOREVERVALIDATOR_CORE_WIDE 1
#define FOREVERVALIDATOR_CORE_MOVES 1   // (it knows blocks that move)
#define nearlist nearlist_wide   // (names of its own: what is inline here is not what it is in the other file)
#include "simulation/backends/hip/generated/core/hip_search_core.cu"

namespace forevervalidator::simulation {
namespace {
__global__ void PlaceMovedSurfacesKernel(const HipPackedSceneHeader *scene, const nearlist::MovedSurface *surfaces, std::uint32_t surfaceCount, std::uint32_t firstMs, std::uint32_t stepMs, std::uint32_t from, std::uint32_t count, HipSceneSurfacePlace *places) {
    namespace detail = hip::collision::detail;
    const std::uint32_t at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const std::uint32_t place = from + at, surface = surfaces[place % surfaceCount].surface;
    HipSceneSurfacePlace its = detail::SceneSection<HipSceneSurfacePlace>(scene, scene->surfacePlaces)[surface];
    const HipSceneSurfaceMotion motion = detail::SceneSection<HipSceneSurfaceMotion>(scene, scene->surfaceMotions)[surface];
    // (MovingSurfaceContacts, SurfaceContactsAt)
    GmIso4 location = detail::MoverLocation(scene, detail::SceneSection<HipSceneMover>(scene, scene->movers)[motion.mover], firstMs + place / surfaceCount * stepMs);
    const GmIso4 *const links = detail::SceneSection<GmIso4>(scene, scene->motionLinks) + motion.firstLink;
    for (std::uint32_t link = 0u; link < motion.linkCount; ++link) location = detail::Compose(links[link], location);
    its.localToWorld = location;
    its.worldToLocal = detail::Inverse(location);
    its.worldBounds = {location.translation, {1.0e30f, 1.0e30f, 1.0e30f}};   // (the present way does not ask for them)
    places[place] = its;
}
}  // namespace
hipError_t PlaceMovedSurfaces(const void *scene, const void *surfaces, std::uint32_t surfaceCount, std::uint32_t firstMs, std::uint32_t stepMs, std::uint32_t rows, void *places) {
    constexpr std::uint32_t AtOnce = 1u << 16u, Block = 64u;
    for (std::uint32_t from = 0u, all = surfaceCount * rows; from < all; from += AtOnce) {
        const std::uint32_t count = std::min(AtOnce, all - from);
        PlaceMovedSurfacesKernel<<<(count - 1u) / Block + 1u, Block>>>(static_cast<const HipPackedSceneHeader *>(scene), static_cast<const nearlist::MovedSurface *>(surfaces), surfaceCount, firstMs, stepMs, from, count, static_cast<HipSceneSurfacePlace *>(places));
    }
    return hipGetLastError();
}
}  // namespace forevervalidator::simulation
