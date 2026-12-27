#include "simulation/runtime/replay_vehicle_simulation.h"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "engine/physics/geometry/plug_surface_material_library.h"
#include "simulation/runtime/replay_vehicle_assembly.h"
#include "simulation/runtime/replay_validation_spawn.h"
#include "engine/game/replay_vehicle_dyna_definition.h"
#include "engine/game/trackmania_race.h"
#include "engine/scene/scene_vehicle_math.h"
ReplayVehicleSimulation::ReplayVehicleSimulation(CTrackManiaRace &race)
    : race_(race) {
  vehicles_.push_back(NewVehicle());
  vehicle_ = vehicles_.front().get();
  race_.BindVehicle(&vehicle_->car);
}

ReplayVehicleSimulation::~ReplayVehicleSimulation() {
  vehicle_->car.DetachPhysicsItem();
  race_.BindVehicle(nullptr);
}

ReplayVehicleSimulation::Vehicle::~Vehicle() {
  wheelSurfaces.Reset(&car);
  car.ClearWheelSurfaceObserver();
}

std::unique_ptr<ReplayVehicleSimulation::Vehicle>
ReplayVehicleSimulation::NewVehicle() {
  auto vehicle = std::make_unique<Vehicle>();
  vehicle->tuning.ResetToDefaults();
  vehicle->vehicleStruct.ResetSimulationState();
  vehicle->car.BindWheelSurfaceObserver(vehicle->wheelSurfaces);
  return vehicle;
}

void ReplayVehicleSimulation::Exchange(std::size_t number) noexcept {
  Vehicle &next = *vehicles_[number];
  if (&next == vehicle_) {
    return;
  }
  vehicle_->car.DetachPhysicsItem();
  vehicle_->parkedTree =
      body_->Solid().ExchangeTree(std::move(next.parkedTree));
  vehicle_ = &next;
  vehicle_->car.AttachPhysicsItem(body_->Item());
  race_.BindVehicle(&vehicle_->car);
}

std::size_t ReplayVehicleSimulation::CarNumber() const {
  return static_cast<std::size_t>(
      std::find_if(vehicles_.begin(), vehicles_.end(),
                   [&](const auto &vehicle) {
                     return vehicle.get() == vehicle_;
                   }) -
      vehicles_.begin());
}

void ReplayVehicleSimulation::ChangeCar(std::size_t number,
                                        ReplayVehicleBody &body) {
  const std::size_t numberNow = CarNumber();
  if (number == numberNow) {
    return;
  }
  const CSceneVehicleCar &before = vehicle_->car;
  const CSceneVehicle::RuntimeClone callbacks =
      static_cast<const CSceneVehicle &>(before).CaptureRuntimeClone();
  parkedSetups_[numberNow] = static_cast<std::uint16_t>(installedSetup_);
  Exchange(number);
  InstallSetup(parkedSetups_[number]);

  // The mod raises the car by the centre of mass of the new one, whose body
  // follows its setup. The caller gives the car that body.
  const float raised = CenterHeight();
  CHmsDyna &dyna = body.Dyna();
  for (CHmsDyna::CHmsStateDyna *state :
       {&dyna.CurrentState(), &dyna.WriteState(), &dyna.TemporaryState()}) {
    const GmVec3 &up = state->rotation.basisY;
    state->position.x += up.x * raised;
    state->position.y += up.y * raised;
    state->position.z += up.z * raised;
  }

  CSceneVehicleCar &car = vehicle_->car;
  car.EnableAbsorbContactCallback(1);
  car.EnablePhysicsUpdates(callbacks.mobil.physicsUpdatesEnabled);
  car.BeginRaceSimulation();
  car.SetTurboRouletteTickOrigin(raceStartTimeMs_.value_or(0u));
  car.VehicleReset();
  for (u32 index = 0u; index < car.WheelGetCount(); ++index) {
    vehicle_->wheelSurfaces.UpdateLocalIsoFromWheel(index, &car.WheelAt(index));
  }
  car.ContinueFrom(before);
}

void ReplayVehicleSimulation::InstallActiveTuning() {
  vehicle_->tuningContainer.SetActiveTuning(vehicle_->tuning);
  vehicle_->car.TuningsSet(&vehicle_->tuningContainer);
}

void ReplayVehicleSimulation::PrepareRaceClips(const RaceClipPlan &plan) {
  clipTunings_.clear();
  raceClipProgress_ = {};
  gravity_ = RaceCarSetup{}.gravity;
  installedSetup_ = 0u;
  for (std::size_t car = 0u; car < parkedSetups_.size(); ++car) {
    parkedSetups_[car] = static_cast<std::uint16_t>(car);
  }
  raceClips_ = plan.Active() ? &plan : nullptr;
  if (raceClips_ == nullptr) {
    return;
  }
  // The first setup is the race's own car as it is made, which has its tuning.
  clipTunings_.reserve(plan.setups.size() - 1u);
  for (std::size_t index = 1u; index < plan.setups.size(); ++index) {
    auto clipTuning = std::make_unique<ClipTuning>();
    clipTuning->tuning.ResetToDefaults();
    clipTuning->unusedStruct.ResetSimulationState();
    clipTuning->installation.Install(plan.setups[index].tuning,
                                     clipTuning->tuning,
                                     clipTuning->unusedStruct);
    clipTunings_.push_back(std::move(clipTuning));
  }
}

CSceneVehicleCarTuning &
ReplayVehicleSimulation::TuningOf(std::size_t setup) noexcept {
  return setup == 0u ? vehicles_.front()->tuning
                     : clipTunings_[setup - 1u]->tuning;
}

const CSceneVehicleCarTuning &
ReplayVehicleSimulation::CurrentTuning() const noexcept {
  return raceClipProgress_.setup == 0u
             ? vehicles_.front()->tuning
             : clipTunings_[raceClipProgress_.setup - 1u]->tuning;
}

void ReplayVehicleSimulation::InstallCurrentSetup() noexcept {
  InstallSetup(raceClipProgress_.setup);
}

void ReplayVehicleSimulation::InstallSetup(std::size_t number) noexcept {
  const RaceCarSetup &setup = raceClips_->setups[number];
  vehicle_->tuningContainer.SetActiveTuning(TuningOf(number));
  vehicle_->car.SetLinearSpeedCap(setup.linearSpeedCap);
  if (raceClips_->changesScale) {
    SetWheelScale(setup.scale);
    vehicle_->collisionModel.SetScale(setup.scale);
  }
  installedSetup_ = number;
}

float ReplayVehicleSimulation::CenterHeight() noexcept {
  std::vector<GmVec3> restPoints;
  std::vector<float> rollingRadii;
  for (const WheelSize &size : vehicle_->wheelSizes) {
    restPoints.push_back(size.restPoint);
    rollingRadii.push_back(size.rollingRadius);
  }
  return VehicleBodyFromTuning(TuningOf(installedSetup_).bodyAirResponse,
                               restPoints.data(), rollingRadii.data(),
                               static_cast<u32>(restPoints.size()))
      .localCenterOfMass.y;
}

// The wheels take their new places at the start of the next step, when the game
// puts each at its rest point less its damper's travel.
void ReplayVehicleSimulation::SetWheelScale(float scale) noexcept {
  for (u32 index = 0u; index < vehicle_->wheelSizes.size(); ++index) {
    CSceneVehicleCar::SSimulationWheel &wheel = vehicle_->car.WheelAt(index);
    const WheelSize &size = vehicle_->wheelSizes[index];
    wheel.surfaceHandler.SetRestPose(
        wheel.surfaceHandler.RestRotation(),
        {size.restPoint.x * scale, size.restPoint.y * scale,
         size.restPoint.z * scale});
    if (raceClips_->WaitsForStart()) {
      // Only version 2.0, which has the triggers.
      wheel.rollingRadius = size.rollingRadius * scale;
    }
  }
}

void ReplayVehicleSimulation::UpdateBody() noexcept {
  // Version 2.0 works it out with the wheels of a car of the usual size.
  const bool usualSize =
      raceClips_->changesScale && raceClips_->WaitsForStart();
  if (usualSize) {
    SetWheelScale(1.0f);
  }
  vehicle_->car.UpdateBodyFromTuning();
  if (usualSize) {
    SetWheelScale(CurrentSetup().scale);
  }
}
std::uint32_t
ReplayVehicleSimulation::RaceTimeMs(std::uint32_t timeMs) const noexcept {
  return raceStartTimeMs_.has_value() && timeMs > *raceStartTimeMs_
             ? timeMs - *raceStartTimeMs_
             : 0u;
}

void ReplayVehicleSimulation::RunRaceClips(std::uint32_t timeMs,
                                           ReplayVehicleBody &body) {
  // The game gives the car the keys of the next tick before it draws a frame.
  // A car that comes in that frame does not get them.
  missesControls_ = DrawFrame(timeMs, body);
}

bool ReplayVehicleSimulation::DrawFrame(std::uint32_t timeMs,
                                        ReplayVehicleBody &body) {
  if (raceClips_ == nullptr || race_.Progress().raceCompleted ||
      (raceClips_->WaitsForStart() && !raceStartTimeMs_.has_value())) {
    return false;
  }
  CHmsDyna::CHmsStateDyna &state = body.Dyna().CurrentState();
  GmVec3 localSpeed;
  body.Dyna().GetLocalLinearSpeed(localSpeed);
  const RaceCarSetup &before = CurrentSetup();
  if (before.magnets) {
    // The mod turns the gravity once per frame, before it starts clips, by the
    // car as the game draws it: between its last two places. The replay does
    // not tell when that was, so here it is right at every tick.
    gravity_ = race_clips::MagnetGravity(
        body.Dyna().WriteState().rotation, before.strongMagnets,
        vehicle_->car.PreviousForwardSpeed(), before.linearSpeedCap,
        raceClips_->strongMagnetsOf13);
  }
  const RaceCarUpdate update = raceClips_->Advance(
      {state.rotation, state.position},
      localSpeed.z * SceneVehicleMath::SpeedKilometersPerHourScale,
      RaceTimeMs(timeMs), raceClipProgress_, state.linearSpeed);
  for (std::uint32_t index = 0u; index < update.carChangeCount; ++index) {
    ChangeCar(update.carChanges[index], body);
  }
  if (update.setup) {
    InstallCurrentSetup();
    const RaceCarSetup &setup = CurrentSetup();
    if (!setup.magnets || !before.magnets) gravity_ = setup.gravity;
  }
  if (update.body) {
    UpdateBody();
  }
  if (update.freeWheeling != ERaceCarFreeWheeling::Stays) {
    vehicle_->car.VehicleFreeWheelingSet(
        update.freeWheeling == ERaceCarFreeWheeling::Starts ? 1 : 0);
  }
  return update.carChangeCount != 0u;
}

void ReplayVehicleSimulation::ResetRaceClips(ReplayVehicleBody &body) {
  raceClips_->Reset(raceClipProgress_);
  ChangeCar(CurrentSetup().car, body);
  gravity_ = CurrentSetup().gravity;
  InstallCurrentSetup();
}

void ReplayVehicleSimulation::ApplyControls(
    const ReplayVehicleControlState &controls) {
  controls_ = {controls.lowSpeedGateA, controls.lowSpeedGateB,
               controls.steering};
  if (missesControls_) {
    missesControls_ = false;
    return;
  }
  vehicle_->car.ApplyControlInput(controls_);
}

void ReplayVehicleSimulation::ApplyWheelMaterialFromTuning() {
  CSceneVehicleCarTuning *activeTuning =
      vehicle_->car.Tunings() != nullptr ? vehicle_->car.Tunings()->ActiveTuning() : nullptr;
  if (activeTuning == nullptr || activeTuning->contactResponse.singleMaterial >=
                                     EPlugSurfaceMaterialId_Count) {
    return;
  }

  CPlugMaterial *material = PlugSurfaceMaterials().Default(
      activeTuning->contactResponse.singleMaterial);
  if (material == nullptr) {
    return;
  }

  for (u32 index = 0u; index < vehicle_->car.WheelGetCount(); ++index) {
    CPlugTree *tree = vehicle_->car.WheelAt(index).surfaceHandler.Tree();
    CPlugSurface *surface = tree != nullptr ? tree->Surface() : nullptr;
    if (surface == nullptr || surface->MaterialCount() != 1u) {
      continue;
    }
    surface->SetMaterialAt(0u, material);
  }
}

std::optional<ReplayDynaParameters>
ReplayVehicleSimulation::BuildDynaParameters() const {
  const u32 wheelCount = vehicle_->car.WheelGetCount();
  if (wheelCount == 0u) {
    return std::nullopt;
  }
  std::vector<GmVec3> restPoints;
  std::vector<float> rollingRadii;
  for (u32 index = 0u; index < wheelCount; ++index) {
    const CSceneVehicleCar::SSimulationWheel &wheel = vehicle_->car.WheelAt(index);
    restPoints.push_back(wheel.surfaceHandler.RestPoint());
    rollingRadii.push_back(wheel.rollingRadius);
  }
  return VehicleBodyFromTuning(CurrentTuning().bodyAirResponse,
                               restPoints.data(), rollingRadii.data(),
                               wheelCount);
}

void ReplayVehicleSimulation::ApplyTransitionActions(
    const ReplayControlTick &tick, ReplayVehicleBody &body) {
  ApplyControls(tick.controls);
  if (tick.actions.establishRaceSpawn) {
    const GmIso4 initialSpawn = body.CaptureCurrentFrame().Location();
    vehicle_->car.EstablishRaceSpawnFrame(initialSpawn);
    race_.SetInitialSpawnLocation(initialSpawn);
  }
  if (tick.actions.enableRaceSimulation) {
    vehicle_->car.BeginRaceSimulation();
  }
  if (tick.actions.resetAtRaceStart) {
    raceStartTimeMs_ = tick.timeMs;
    vehicle_->car.SetTurboRouletteTickOrigin(tick.timeMs);
    vehicle_->car.VehicleBlockSpeedSet(0);
    vehicle_->car.VehicleReset();
    for (u32 index = 0u; index < vehicle_->car.WheelGetCount(); ++index) {
      vehicle_->wheelSurfaces.UpdateLocalIsoFromWheel(index, &vehicle_->car.WheelAt(index));
    }
  }
}

ReplayVehiclePreparationResult ReplayVehicleSimulation::Start(
    const ReplaySimulationDefinition &definition,
    const ReplayControlTick &tick, ReplayVehicleBody &body,
    bool staticSceneReady) {
  body_ = &body;
  Exchange(0u);
  vehicles_.resize(1u);
  ReplayVehiclePreparationResult result = StartVehicle(
      definition, definition.vehicle, tick, body, staticSceneReady);
  if (definition.otherCars.empty()) {
    PrepareRaceClips(definition.raceClips);
    return result;
  }
  const ReplayDynaParameters firstBody = body.CaptureDynaParameters();
  for (const RaceCarChoice &choice : definition.otherCars) {
    const VehicleSimulationDefinition &other = choice.vehicle;
    if (result != ReplayVehiclePreparationResult::Ready) {
      return result;
    }
    vehicles_.push_back(NewVehicle());
    Exchange(vehicles_.size() - 1u);
    body.InstallDynaParameters(other.dynaParameters);
    result = StartVehicle(definition, other, tick, body, staticSceneReady);
  }
  Exchange(0u);
  body.InstallDynaParameters(firstBody);
  body.InstallPhysicalParameters(firstBody);
  PrepareRaceClips(definition.raceClips);
  return result;
}

ReplayVehiclePreparationResult ReplayVehicleSimulation::StartVehicle(
    const ReplaySimulationDefinition &definition,
    const VehicleSimulationDefinition &vehicleDefinition,
    const ReplayControlTick &tick, ReplayVehicleBody &body,
    bool staticSceneReady) {
  InstallReplayVehicleInitialParameters(vehicleDefinition.initialParameters,
                                        vehicle_->car);
  vehicle_->car.SetRaceClock(definition.raceClockMs);
  ApplyControls(tick.controls);
  if (tick.actions.establishRaceSpawn) {
    const GmIso4 initialSpawn = body.CaptureCurrentFrame().Location();
    vehicle_->car.EstablishRaceSpawnFrame(initialSpawn);
    race_.SetInitialSpawnLocation(initialSpawn);
  }
  if (tick.actions.enableRaceSimulation) {
    vehicle_->car.BeginRaceSimulation();
  }
  vehicle_->tuningInstallation.Install(vehicleDefinition.tuning,
                                       vehicle_->tuning,
                                       vehicle_->vehicleStruct);
  InstallReplayVehicleWheels(vehicleDefinition.wheels, vehicle_->car, vehicle_->vehicleStruct);
  InstallActiveTuning();
  raceStartTimeMs_.reset();
  missesControls_ = false;

  for (u32 index = 0u; index < vehicle_->car.WheelGetCount(); ++index) {
    CSceneVehicleCar::SSimulationWheel &wheel = vehicle_->car.WheelAt(index);
    vehicle_->wheelSurfaces.BeginWheelFromReplayState(index, &wheel);
    wheel.realTimeState.peerCorpusId = {};
  }
  if (tick.actions.resetAtRaceStart) {
    raceStartTimeMs_ = tick.timeMs;
    vehicle_->car.SetTurboRouletteTickOrigin(tick.timeMs);
    vehicle_->car.VehicleBlockSpeedSet(0);
    vehicle_->car.VehicleReset();
    for (u32 index = 0u; index < vehicle_->car.WheelGetCount(); ++index) {
      vehicle_->wheelSurfaces.UpdateLocalIsoFromWheel(index, &vehicle_->car.WheelAt(index));
    }
  }

  if (staticSceneReady) {
    if (!vehicle_->collisionModel.Build(vehicleDefinition.collisionModel)) {
      return ReplayVehiclePreparationResult::CollisionModelConstructionFailed;
    }
    std::unique_ptr<CPlugTree> collisionTree = vehicle_->collisionModel.ReleaseTree();
    if (collisionTree == nullptr) {
      return ReplayVehiclePreparationResult::CollisionTreeUnavailable;
    }
    body.Solid().SetTree(collisionTree.release(), 0);
    vehicle_->wheelSurfaces.BindCollisionShapes(vehicle_->collisionModel,
                                       vehicleDefinition.wheels, vehicle_->car);
  }

  vehicle_->wheelSizes.clear();
  for (u32 index = 0u; index < vehicle_->car.WheelGetCount(); ++index) {
    const CSceneVehicleCar::SSimulationWheel &wheel = vehicle_->car.WheelAt(index);
    vehicle_->wheelSizes.push_back(
        {wheel.surfaceHandler.RestPoint(), wheel.rollingRadius});
  }

  vehicle_->car.AttachPhysicsItem(body.Item());
  vehicle_->car.BindVehicleStruct(vehicle_->vehicleStruct);
  vehicle_->materials.Install(vehicle_->car, vehicleDefinition.materials);
  vehicle_->turboSound.Install(vehicle_->car);
  vehicle_->car.OnEnterScene();
  ApplyWheelMaterialFromTuning();
  body.InstallPhysicalParameters(body.CaptureDynaParameters());
  return ReplayVehiclePreparationResult::Ready;
}

void ReplayVehicleSimulation::PrepareStep(
    const ReplayControlTick &tick, ReplayVehicleBody &body) {
  ApplyTransitionActions(tick, body);
  body.InstallPhysicalParameters(body.CaptureDynaParameters());
  RunStartTriggers(tick, body);
}

void ReplayVehicleSimulation::RunStartTriggers(const ReplayControlTick &tick,
                                               ReplayVehicleBody &body) {
  if (tick.actions.resetAtRaceStart && raceClips_ != nullptr &&
      raceClips_->WaitsForStart()) {
    DrawFrame(tick.timeMs, body);
  }
}

bool ReplayVehicleSimulation::Respawn(std::uint32_t timeMs,
                                      ReplayVehicleBody &body) {
  if (!race_.HasRespawnLocation()) {
    return false;
  }

  const bool resetsBefore =
      raceClips_ != nullptr && raceClips_->resetsBeforeRespawn;
  if (resetsBefore) {
    ResetRaceClips(body);
    UpdateBody();
  }
  vehicle_->car.VehicleReset();

  CHmsDyna &dyna = body.Dyna();
  dyna.CurrentState().Reset();
  dyna.WriteState().Reset();
  dyna.TemporaryState().Reset();
  dyna.ClearCollisionReplacements();
  vehicle_->car.VehicleBlockSpeed2Set(0);

  const std::optional<ReplayDynaParameters> parameters = BuildDynaParameters();
  if (parameters.has_value()) {
    body.InstallDynaParameters(*parameters);
  }
  dyna.SetLocation(race_.RespawnLocation());
  // The game hands them over after a respawn.
  vehicle_->car.ApplyControlInput(controls_);
  if (raceClips_ != nullptr && !resetsBefore) {
    ResetRaceClips(body);
  }
  DrawFrame(timeMs, body);
  return true;
}

std::optional<u32> ReplayVehicleSimulation::FinishTimeMs() const {
  const ReplayRaceProgress &progress = race_.Progress();
  return progress.raceCompleted
             ? std::optional<u32>(progress.lastPrepareTimeMs)
             : std::nullopt;
}

ReplayVehicleSimulation::RuntimeClone
ReplayVehicleSimulation::CaptureRuntimeClone() const {
    RuntimeClone clone;
    CaptureRuntimeClone(clone);
    return clone;
}

std::size_t ReplayVehicleSimulation::CarOf(
        const RuntimeClone &clone) const noexcept {
    return raceClips_ == nullptr
                   ? 0u
                   : raceClips_->setups[clone.raceClips.setup].car;
}

void ReplayVehicleSimulation::CaptureRuntimeClone(
        RuntimeClone &clone) const {
    vehicle_->car.CaptureRuntimeClone(clone.car);
    vehicle_->wheelSurfaces.CaptureRuntimeClone(clone.wheelSurfaces);
    clone.raceClips = raceClipProgress_;
    clone.carNumber = static_cast<std::uint32_t>(CarNumber());
    clone.carScale = CarScale();
    clone.gravity = gravity_;
    clone.raceStartTimeMs = raceStartTimeMs_;
    clone.missesControls = missesControls_;
    clone.parkedSetups = parkedSetups_;
}

bool ReplayVehicleSimulation::CanRestoreRuntimeClone(
        const RuntimeClone &clone) const noexcept {
    if (raceClips_ != nullptr &&
        clone.raceClips.setup >= raceClips_->setups.size()) {
        return false;
    }
    const Vehicle &vehicle = *vehicles_[CarOf(clone)];
    return vehicle.car.CanRestoreRuntimeClone(clone.car) &&
           vehicle.wheelSurfaces.CanRestoreRuntimeClone(
                   clone.wheelSurfaces, vehicle.car);
}

void ReplayVehicleSimulation::RestoreRuntimeClone(
        const RuntimeClone &clone) noexcept {
    Exchange(CarOf(clone));
    vehicle_->car.RestoreRuntimeClone(clone.car);
    vehicle_->wheelSurfaces.RestoreRuntimeClone(clone.wheelSurfaces, vehicle_->car);
    if (raceClips_ != nullptr) {
        raceClipProgress_ = clone.raceClips;
        gravity_ = clone.gravity;
        missesControls_ = clone.missesControls;
        parkedSetups_ = clone.parkedSetups;
        raceStartTimeMs_ = clone.raceStartTimeMs;
        InstallCurrentSetup();
    }
}
