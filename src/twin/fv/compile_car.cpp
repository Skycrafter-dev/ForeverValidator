// Twin FV adapter: CarForceConsts from CudaHostStaticConfiguration.
#include "compile_car.h"
#include "car_tuning.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

#include "simulation/backends/cuda/cuda_static_configuration.h"

namespace tw::fv {

using forevervalidator::simulation::CudaHostStaticConfiguration;
using forevervalidator::simulation::CudaTransmissionArrayId;

namespace {

bool IsPow2(float v) {
    if (!(v >= 1.0f)) return false;
    int e = 0;
    return std::frexp(v, &e) == 0.5f;
}

}  // namespace

bool CompileCarForceConsts(const CudaHostStaticConfiguration &cfg, CarForceConsts *out, std::string *diag,
                           std::size_t setup) {
    std::string local;
    if (diag == nullptr) diag = &local;
    // the car as the map's clips leave it (the original car first), and its slice of the force fields
    const bool original = cfg.carSetups.empty();
    if (setup >= (original ? 1u : cfg.carSetups.size())) { *diag = "no such car setup"; return false; }
    const std::size_t fieldCount = original ? cfg.forceFields.size() : cfg.forceFields.size() / cfg.carSetups.size();
    CarForceConsts k{};
    const auto &t = original ? cfg.tuning : cfg.carSetups[setup].tuning;
    const auto &gd = t.gearedDrive;
    // what does not come with the setup: of the car itself
    const std::uint32_t number = original ? 0u : cfg.carSetups[setup].car;
    if (number > cfg.otherCars.size()) { *diag = "no such car"; return false; }
    const CudaHostStaticConfiguration &made = number == 0u ? cfg : cfg.otherCars[number - 1u];
    const auto &dp = original ? cfg.dynaParameters : cfg.carSetups[setup].dynaParameters;
    if (t.handlingModel != 5u && original) {
        *diag = "handling model is not GearedDrive (5)";
        return false;
    }
    TakeTuning(t, k);
    // (the game gives the body its limit once, as the car comes to the race: OnEnterScene)
    k.bodyMaxAngularSpeed = AngularSpeedLimit((original ? t : cfg.carSetups[0].tuning).contactResponse.pointImpulseAngularSpeedMax);
    if (t.wheelForceMode != 2u) { *diag = "wheel force mode is not FollowAbsorbWithImpulse (2)"; return false; }

    k.changes = original ? 0u : tw::model::kCarOfClips;
    if (!original && cfg.carSetups[setup].magnets)
        k.changes |= tw::model::kCarMagnets | (cfg.carSetups[setup].strongMagnets ? tw::model::kCarStrongMagnets : 0u);
    k.mass = dp.mass;
    k.invMass = 1.0f / dp.mass;
    const auto &I = dp.inverseBodyInertia;
    if (I.basisX.y != 0.0f || I.basisX.z != 0.0f || I.basisY.x != 0.0f || I.basisY.z != 0.0f || I.basisZ.x != 0.0f ||
        I.basisZ.y != 0.0f) {
        *diag = "body inverse inertia is not diagonal";
        return false;
    }
    k.inertiaInvBody[0] = I.basisX.x;
    k.inertiaInvBody[1] = I.basisY.y;
    k.inertiaInvBody[2] = I.basisZ.z;
    k.com[0] = dp.localCenterOfMass.x;
    k.com[1] = dp.localCenterOfMass.y;
    k.com[2] = dp.localCenterOfMass.z;
    k.gravity[0] = k.gravity[1] = k.gravity[2] = 0.0f;
    for (std::size_t i = 0; i < fieldCount; ++i) {
        const auto &f = cfg.forceFields[setup * fieldCount + i];
        if (f.type != forevervalidator::simulation::CudaForceFieldType::Uniform) {
            *diag = "Ball force field (position dependent) not modelled";
            return false;
        }
        k.gravity[0] += f.vector.x;
        k.gravity[1] += f.vector.y;
        k.gravity[2] += f.vector.z;
    }
    k.zoneLinDamp = cfg.zoneLinearDampingCoefficient;
    k.zoneAngDamp = cfg.zoneAngularDampingCoefficient;
    k.angularDampingScale = dp.angularDampingScale;
    const auto &ip = made.initialParameters;
    k.linearSpeedCap = original ? ip.linearSpeedCap : cfg.carSetups[setup].linearSpeedCap;
    k.reverseGearSpeedThreshold = ip.reverseGearSpeedThreshold;
    k.waterBoxCenter[0] = ip.waterBoxLocal.center.x;
    k.waterBoxCenter[1] = ip.waterBoxLocal.center.y;
    k.waterBoxCenter[2] = ip.waterBoxLocal.center.z;
    k.waterBoxHalf[0] = ip.waterBoxLocal.halfExtents.x;
    k.waterBoxHalf[1] = ip.waterBoxLocal.halfExtents.y;
    k.waterBoxHalf[2] = ip.waterBoxLocal.halfExtents.z;
    k.frozenByWaterBox = ip.waterBoxLocal.halfExtents.x < 0.0f ? 1u : 0u;

    // wheels; span = 2 * halfExtent.z of the rest points (wheels.cpp:810-857), of the car at its usual size: the game
    // works it out with the body, which 1.3 never does again and 2.0 with the usual wheels
    float zmin = 0.0f, zmax = 0.0f;
    const auto &wheels = original ? made.wheels : cfg.carSetups[setup].wheels;
    for (int w = 0; w < 4; ++w) {
        const auto &d = wheels.wheels[static_cast<std::size_t>(w)];
        const auto &p = d.restSurfacePose.translation;
        k.wheel[w].rest[0] = p.x;
        k.wheel[w].rest[1] = p.y;
        k.wheel[w].rest[2] = p.z;
        k.wheel[w].forcePoint[0] = d.forceApplicationPoint.x;
        k.wheel[w].forcePoint[1] = d.forceApplicationPoint.y;
        k.wheel[w].forcePoint[2] = d.forceApplicationPoint.z;
        k.wheel[w].front = d.axle == VehicleWheelAxle::Front ? 1u : 0u;
        k.wheel[w].killsLateral = d.killsLateralSpeedOnContact ? 1u : 0u;
        const float z = made.wheels.wheels[static_cast<std::size_t>(w)].restSurfacePose.translation.z;
        if (w == 0) {
            zmin = zmax = z;
        } else {
            if (z < zmin) zmin = z;
            if (zmax < z) zmax = z;
        }
    }
    const std::size_t shapeCount = made.collisionShapes.size();
    if (shapeCount == 0u || shapeCount > 8u) { *diag = "car collision model is not 1 to 8 shapes"; return false; }
    for (std::size_t i = 0; i < 8u; ++i) k.wheelOfShape[i] = i < shapeCount ? std::int8_t{-2} : std::int8_t{-1};
    for (std::size_t i = 0; i < shapeCount; ++i) {   // indexed by tree (traversal) order
        const auto &sh = made.collisionShapes[i];
        const std::uint32_t wi = sh.wheelIndex;
        if ((wi != UINT32_MAX && wi > 3u) || sh.traversalOrder >= shapeCount || k.wheelOfShape[sh.traversalOrder] != -2) {
            *diag = "collision shapes: bad wheel index or traversal order";
            return false;
        }
        k.wheelOfShape[sh.traversalOrder] = wi == UINT32_MAX ? std::int8_t{-1} : static_cast<std::int8_t>(wi);
    }
    const float halfZ = (zmax - zmin) * 0.5f;   // GmBoxAligned::SetMinMax half extent
    const float span = halfZ + halfZ;
    for (int w = 0; w < 4; ++w) k.wheel[w].halfSpanSigned = (k.wheel[w].front ? span : -span) * 0.5f;

    if (k.older == tw::model::kGeared && (gd.burnout.exitDurationTicks == 0u || gd.burnout.durationTicks == 0u)) { *diag = "zero burnout duration"; return false; }

    auto array = [&](CudaTransmissionArrayId id, float *dst, const char *name) {
        const auto &d = gd.transmissionArrays[static_cast<std::size_t>(id)];
        if (d.valueCount < 6u || d.firstValue + d.valueCount > made.transmissionValues.size()) {
            *diag = std::string("transmission array ") + name + " has fewer than 6 values";
            return false;
        }
        for (int i = 0; i < 6; ++i) dst[i] = made.transmissionValues[d.firstValue + static_cast<std::uint32_t>(i)];
        return true;
    };
    auto &ke = k.engine;
    if (!array(CudaTransmissionArrayId::GearSpeedRatio, ke.ratio, "gearSpeedRatio") ||
        !array(CudaTransmissionArrayId::UpshiftThreshold, ke.upshift, "upshift") ||
        !array(CudaTransmissionArrayId::DownshiftThreshold, ke.downshift, "downshift"))
        return false;

    // materials
    if (made.materials.empty() || made.materials.size() > 32u) { *diag = "material table size outside 1..32"; return false; }
    k.materialCount = static_cast<std::uint32_t>(made.materials.size());
    for (std::size_t i = 0; i < made.materials.size(); ++i) {
        const auto &m = made.materials[i];
        auto &o = k.material[i];
        TakeMaterial(m, !made.fakeContactTextureRgb.empty(), o);
        if (o.usesFakeTexture && (!IsPow2(o.fakePeriodX) || !IsPow2(o.fakePeriodZ))) {
            *diag = "fake-contact period is not a power of two (fmod_pow2)";
            return false;
        }
    }
    for (int id = 0; id < 32; ++id) {
        std::uint32_t idx = 0u;
        if (static_cast<std::size_t>(id) < made.materialIndexByNaturalId.size()) idx = made.materialIndexByNaturalId[id];
        if (idx >= k.materialCount) {
            if (static_cast<std::size_t>(id) < made.materialIndexByNaturalId.size() && id < 31) {
                *diag = "material remap points outside the table";
                return false;
            }
            idx = 0u;
        }
        k.remap[id] = static_cast<std::uint8_t>(idx);
    }
    if (!made.fakeContactTextureRgb.empty()) {
        if (made.fakeContactTextureRgb.size() != 128u * 128u * 3u) { *diag = "fake-contact texture is not 128x128 RGB"; return false; }
        for (std::size_t p = 0; p < 128u * 128u; ++p) k.fakeTextureRed[p] = made.fakeContactTextureRgb[3u * p];
    }

    const int curve = TakeCurves(t, made.curveKeys.data(), static_cast<std::uint32_t>(made.curveKeys.size()), k);
    if (curve >= 0) { *diag = "curve " + std::to_string(curve) + ": too many keys or not sorted"; return false; }

    tw::model::FinalizeCarForceConsts(&k);
    *out = k;
    return true;
}

namespace {

bool SameBody(const CarForceConsts &a, const CarForceConsts &b) {
    return a.mass == b.mass && a.angularDampingScale == b.angularDampingScale &&
           std::memcmp(a.com, b.com, sizeof a.com) == 0 &&
           std::memcmp(a.inertiaInvBody, b.inertiaInvBody, sizeof a.inertiaInvBody) == 0;
}

void TakeBody(const CarForceConsts &from, CarForceConsts *car) {
    car->mass = from.mass;
    car->invMass = from.invMass;
    car->angularDampingScale = from.angularDampingScale;
    std::memcpy(car->com, from.com, sizeof car->com);
    std::memcpy(car->inertiaInvBody, from.inertiaInvBody, sizeof car->inertiaInvBody);
}

}  // namespace

bool CompileRaceClipCars(const CudaHostStaticConfiguration &cfg, bool always, RaceClipCars *out, std::string *diag) {
    const RaceClipPlan &plan = cfg.raceClips;
    *out = {};
    if (!plan.Active() && !always) return true;
    const std::size_t actions = plan.sideEffects.size();
    const std::size_t setupCount = plan.Active() ? cfg.carSetups.size() : 1u;
    constexpr std::size_t kLimit = 0xFFFFu;   // RaceClipState counts in 16 bits
    const auto refuse = [&] {
        if (diag) *diag = "race clips: tables outside the twin's limits";
        return false;
    };
    if (setupCount == 0u || setupCount > kLimit || plan.clips.size() >= kLimit || plan.startDelays.size() > kLimit ||
        plan.nextSetup.size() != setupCount * actions || plan.bodySetup.size() != setupCount * actions)
        return refuse();
    // (see ProgressOf)
    if (plan.countsDistance && std::any_of(plan.clips.begin(), plan.clips.end(), [](const RaceClip &clip) {
            return clip.startedBit != NoRaceClipBit && clip.startedBit >= 32u;
        }))
        return refuse();
    std::vector<CarForceConsts> setups(setupCount);
    // the first setup with the same body, and with the same engine limit
    std::vector<std::uint32_t> bodyOf(setupCount), engineOf(setupCount);
    bool slips = false;
    for (std::size_t setup = 0; setup < setupCount; ++setup) {
        if (!CompileCarForceConsts(cfg, &setups[setup], diag, setup)) return false;
        slips = slips || setups[setup].older == tw::model::kOlderSlip;
        std::uint32_t &body = bodyOf[setup], &engine = engineOf[setup];
        while (!SameBody(setups[body], setups[setup])) ++body;
        while (setups[engine].engine.rpmMax != setups[setup].engine.rpmMax) ++engine;
    }
    const auto modelOf = [&](std::uint32_t setup) { return plan.Active() ? cfg.carSetups[setup].car : 0u; };
    if (cfg.otherCars.size() >= std::size(RaceClipCars::Car{}.left)) return refuse();
    out->modelCount = 1u + cfg.otherCars.size();
    // The setup that a car is left in only says how high its centre of mass is when it comes back: the first with that height.
    for (std::uint32_t setup = 0u; setup < setupCount; ++setup) {
        std::uint32_t first = 0u;
        while (modelOf(first) != modelOf(setup) || setups[first].com[1] != setups[setup].com[1]) ++first;
        out->leftAs.push_back(first);
    }
    // `now` in place of the car model that `car` has, which stays as it is.
    const auto leave = [&](RaceClipCars::Car &car, std::uint32_t now) {
        if (modelOf(now) == modelOf(car.setup)) return;
        car.left[modelOf(car.setup)] = out->leftAs[car.setup];
        car.left[modelOf(now)] = 0u;   // (it is not left)
    };
    std::map<RaceClipCars::Car, std::uint32_t> numbers;
    const auto carNumber = [&](const RaceClipCars::Car &car) {
        const auto [known, added] = numbers.emplace(car, static_cast<std::uint32_t>(out->cars.size()));
        if (added) out->cars.push_back(car);
        return known->second;
    };
    RaceClipCars::Car first{0u, bodyOf[0], engineOf[0], {}};
    for (std::uint32_t model = 0u; model <= cfg.otherCars.size(); ++model) first.left[model] = model;   // (as made)
    carNumber(first);
    bool original = true;
    for (std::size_t i = 0; i < out->cars.size(); ++i) {
        if (out->cars.size() > kLimit) return refuse();
        const RaceClipCars::Car car = out->cars[i];
        CarForceConsts constants = setups[car.setup];
        TakeBody(setups[car.body], &constants);
        constants.engine.rpmMax = setups[car.engine].engine.rpmMax;
        if (slips) constants.changes |= tw::model::kCarSlipMemory;
        out->constants.push_back(constants);
        for (std::size_t action = 0; action < actions; ++action) {
            const std::uint32_t setup = plan.nextSetup[car.setup * actions + action];
            const std::uint32_t body = plan.bodySetup[car.setup * actions + action];
            const bool updatesBody = body != RaceCarUpdate::NoBody;
            if (setup >= setupCount || (updatesBody && body >= setupCount)) return refuse();
            RaceClipCars::Car next = car;
            leave(next, setup);
            next.setup = setup;
            if (updatesBody) {   // another car always gets a new body
                next.body = bodyOf[body];
                next.engine = engineOf[body];
            }
            out->next.push_back(carNumber(next));
            if (updatesBody) next.setup = body;
            out->body.push_back(updatesBody ? carNumber(next) : body);
        }
        // ReplayVehicleSimulation::Respawn: triggers update the original car, clips give the body of the car as it is
        RaceClipCars::Car again = car;
        leave(again, 0u);
        again.setup = 0u;
        again.body = plan.WaitsForStart() ? bodyOf[0] : bodyOf[car.setup];
        if (plan.WaitsForStart()) again.engine = engineOf[0];
        const std::uint32_t after = carNumber(again);
        out->afterRespawn.push_back(after);
        original = original && after == 0u;
    }
    if (original) out->afterRespawn.clear();
    if (!cfg.otherCars.empty()) {
        for (const RaceClipCars::Car &car : out->cars) {
            const std::uint32_t now = modelOf(car.setup);
            out->models.push_back(static_cast<std::uint8_t>(now));
            for (std::uint32_t model = 0u; model < std::size(car.left); ++model)
                out->centreHeights.push_back(setups[model == now ? car.setup : car.left[model]].com[1]);
        }
    }
    return true;
}

bool CompileWaterZone(const CudaHostStaticConfiguration &cfg, tw::model::WaterZone *out, std::vector<std::uint8_t> *cells,
                      std::string *diag) {
    *out = tw::model::WaterZone{};
    cells->clear();
    if (!cfg.water.present) return true;      // no water: zone disabled
    const auto &g = cfg.water;
    const std::size_t count = static_cast<std::size_t>(g.dimensions.x) * g.dimensions.y;
    if (cfg.waterOccupancy.size() != count) {
        if (diag) *diag = "water occupancy size mismatch";
        return false;
    }
    // CSceneVehicleWaterZone::Configure (collision_zone.cpp:35-80)
    const bool declaresPlaneMap = !cfg.waterPlaneIndices.empty() || !cfg.waterPlanes.empty() || g.outsidePlaneIndex != 0u;
    bool hasPlaneMap = declaresPlaneMap && cfg.waterPlaneIndices.size() == count && g.outsidePlaneIndex <= cfg.waterPlanes.size();
    if (hasPlaneMap)
        for (std::uint8_t v : cfg.waterPlaneIndices) hasPlaneMap = hasPlaneMap && v <= cfg.waterPlanes.size();
    if (declaresPlaneMap && !hasPlaneMap) return true;   // FV disables the zone
    *cells = hasPlaneMap ? cfg.waterPlaneIndices : cfg.waterOccupancy;
    cells->resize(count + 4u, 0u);   // the batch kernel's byte gather reads up to 3 bytes past a cell
    out->enabled = 1u;
    out->cellSize[0] = g.cellSize.x;
    out->cellSize[1] = g.cellSize.y;
    out->origin[0] = g.origin.x;
    out->origin[1] = g.origin.y;
    out->dims[0] = g.dimensions.x;
    out->dims[1] = g.dimensions.y;
    out->outsideValue = static_cast<std::uint8_t>(hasPlaneMap ? g.outsidePlaneIndex : g.outsideOccupancy);
    out->surfaceHeight = g.surfaceHeight;
    out->secondaryCullHeight = g.secondaryCullHeight;
    out->cells = cells->data();
    return true;
}

}  // namespace tw::fv
