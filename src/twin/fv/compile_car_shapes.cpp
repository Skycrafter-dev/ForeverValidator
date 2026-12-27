// See compile_car_shapes.h.
#include "compile_car_shapes.h"

#include <cstdint>

#include "engine/physics/geometry/gm_surface.h"
#include "simulation/backends/cuda/cuda_static_configuration.h"

namespace tw::fv {

using forevervalidator::simulation::CudaHostStaticConfiguration;
using forevervalidator::simulation::CudaVehicleCollisionShape;

namespace {
void CopyIso(const GmIso4 &a, tw::collide::Iso *o) {
    const GmVec3 *cols[3] = {&a.rotation.basisX, &a.rotation.basisY, &a.rotation.basisZ};
    for (int c = 0; c < 3; ++c) { o->r[3 * c] = cols[c]->x; o->r[3 * c + 1] = cols[c]->y; o->r[3 * c + 2] = cols[c]->z; }
    o->t[0] = a.translation.x; o->t[1] = a.translation.y; o->t[2] = a.translation.z;
}

bool Compile(const std::vector<CudaVehicleCollisionShape> &shapes, const VehicleWheelSetDefinition &wheels,
             tw::collide::CarShapes *out, std::string *diag) {
    tw::collide::CarShapes k;
    if (shapes.empty() || shapes.size() > 8u) { *diag = "car collision model is not 1 to 8 shapes"; return false; }
    bool seen[8] = {};
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        const CudaVehicleCollisionShape &sh = shapes[i];
        if (sh.traversalOrder >= shapes.size() || seen[sh.traversalOrder]) { *diag = "collision shapes: bad traversal order"; return false; }
        const bool sphere = sh.surfaceType == static_cast<std::uint32_t>(GmSurf::EGmSurfType::Sphere);
        if (!sphere && sh.surfaceType != static_cast<std::uint32_t>(GmSurf::EGmSurfType::Ellipsoid)) {
            *diag = "collision shape is neither an ellipsoid nor a sphere";
            return false;
        }
        seen[sh.traversalOrder] = true;
        tw::collide::CarShape &o = k.shape[sh.traversalOrder];
        CopyIso(sh.bodyPose, &o.bodyPose);
        o.radii[0] = sh.localBounds.halfExtents.x; o.radii[1] = sh.localBounds.halfExtents.y; o.radii[2] = sh.localBounds.halfExtents.z;
        if (sphere) k.sphere[sh.traversalOrder] = o.radii[0] = o.radii[2] = o.radii[1];
        if (sh.wheelIndex == UINT32_MAX) {
            o.wheel = -1;
        } else {
            if (sh.wheelIndex > 3u || sh.parentShapeIndex != UINT32_MAX) { *diag = "wheel shape with a parent or bad wheel index"; return false; }
            o.wheel = static_cast<std::int32_t>(sh.wheelIndex);
        }
    }
    // The stages take 8. The others are a body shape of a millimetre in the middle of a real one, which nothing reaches.
    int body = 0;
    while (body < static_cast<int>(shapes.size()) && k.shape[body].wheel >= 0) ++body;
    if (shapes.size() < 8u && body == static_cast<int>(shapes.size())) { *diag = "car collision model has no body"; return false; }
    for (std::size_t i = shapes.size(); i < 8u; ++i) {
        k.shape[i] = k.shape[body];
        k.shape[i].radii[0] = k.shape[i].radii[1] = k.shape[i].radii[2] = 1.0e-3f;
    }
    for (int w = 0; w < 4; ++w) CopyIso(wheels.wheels[static_cast<std::size_t>(w)].restSurfacePose, &k.wheelRest[w]);
    *out = k;
    return true;
}

}  // namespace

bool CompileCarShapes(const CudaHostStaticConfiguration &cfg, tw::collide::CarShapes *out, std::string *diag) {
    return Compile(cfg.collisionShapes, cfg.wheels, out, diag);
}

bool CompileRaceClipShapes(const CudaHostStaticConfiguration &cfg, const std::vector<RaceClipCars::Car> &cars,
                           std::vector<tw::collide::CarShapes> *out, std::vector<float> *scales, std::string *diag) {
    out->clear();
    scales->clear();
    if (!cfg.raceClips.changesScale && cfg.otherCars.empty()) return true;
    out->resize(cars.size());
    for (std::size_t i = 0; i < cars.size(); ++i) {
        const auto &setup = cfg.carSetups[cars[i].setup];
        const CudaHostStaticConfiguration &car = setup.car == 0u ? cfg : cfg.otherCars[setup.car - 1u];
        if (!Compile(forevervalidator::simulation::ScaledCollisionShapes(car.collisionShapes, setup.scale), setup.wheels,
                     &(*out)[i], diag))
            return false;
        scales->push_back(setup.scale);
    }
    return true;
}

}  // namespace tw::fv
