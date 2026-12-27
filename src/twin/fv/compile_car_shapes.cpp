// See compile_car_shapes.h.
#include "compile_car_shapes.h"

#include <cstdint>

#include "car_tuning.h"
#include "simulation/backends/cuda/cuda_static_configuration.h"

namespace tw::fv {

using forevervalidator::simulation::CudaHostStaticConfiguration;
using forevervalidator::simulation::CudaVehicleCollisionShape;

namespace {

bool Compile(const std::vector<CudaVehicleCollisionShape> &shapes, const VehicleWheelSetDefinition &wheels,
             tw::collide::CarShapes *out, std::string *diag) {
    tw::collide::CarShapes k;
    const char *const wrong = TakeShapes(shapes.data(), static_cast<std::uint32_t>(shapes.size()), wheels.wheels.data(), k);
    if (wrong != nullptr) {
        *diag = wrong;
        return false;
    }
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
