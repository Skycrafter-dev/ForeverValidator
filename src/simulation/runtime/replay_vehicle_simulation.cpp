#include "simulation/runtime/replay_vehicle_simulation.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <forevervalidator/input_state.h>

#include "engine/core/binary32_math.h"
#include "engine/physics/geometry/plug_surface_material_library.h"
#include "simulation/runtime/replay_vehicle_assembly.h"
#include "simulation/runtime/replay_validation_spawn.h"
#include "engine/game/replay_vehicle_dyna_definition.h"
#include "engine/game/trackmania_race.h"
#include "engine/scene/replay_static_scene_corpuses.h"
#include "engine/scene/scene_vehicle_math.h"
ReplayVehicleSimulation::ReplayVehicleSimulation(CTrackManiaRace &race)
    : race_(race) {
  vehicles_.push_back(NewVehicle());
  vehicle_ = vehicles_.front().get();
  race_.BindVehicle(&vehicle_->car);
  race_.SetWaypointObserver(this);
}

ReplayVehicleSimulation::~ReplayVehicleSimulation() {
  vehicle_->car.DetachPhysicsItem();
  race_.BindVehicle(nullptr);
  race_.SetWaypointObserver(nullptr);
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
  scripts_.reset();
  scriptTuning_.reset();
  for (const std::unique_ptr<Vehicle> &vehicle : vehicles_) {
    vehicle->car.SetContactObserver(nullptr);
  }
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
  clipTunings_.resize(plan.setups.size() - 1u);
  if (plan.scripts != nullptr) {
    scripts_ = std::make_unique<ReplayVehicleScripts>(plan, *this);
    if (plan.scripts->Handles(
            forevervalidator::scripts::ScriptEvent::VehicleCollision)) {
      for (const std::unique_ptr<Vehicle> &vehicle : vehicles_) {
        vehicle->car.SetContactObserver(this);
      }
    }
  }
}

namespace {

std::uint32_t BlockNumber(const RaceScriptPlan &plan, std::uint32_t placement) {
  return placement < plan.numberOfPlacement.size()
             ? plan.numberOfPlacement[placement]
             : RaceScriptContact::UnlistedBlock;
}

} // namespace

void ReplayVehicleSimulation::OnWaypoint(RaceWaypoint waypoint,
                                         u32 raceBlockId) {
  using namespace forevervalidator::scripts;
  if (scripts_ == nullptr) {
    return;
  }
  ++scriptCallsInStep_;
  if (scripts_->Runs()) {
    // The script's own doing; it raises the event.
    passed_ = waypoint == RaceWaypoint::Finish ? ScriptWaypoint::Finish
              : waypoint == RaceWaypoint::Lap  ? ScriptWaypoint::Lap
                                               : ScriptWaypoint::CheckPoint;
    return;
  }
  const std::uint32_t block =
      BlockNumber(scripts_->Plan(), raceBlockId - 1u);
  if (block == RaceScriptContact::UnlistedBlock || scriptBody_ == nullptr) {
    return;
  }
  scripts_->Waypoint(waypoint == RaceWaypoint::Finish ? ScriptEvent::Finish
                     : waypoint == RaceWaypoint::Lap  ? ScriptEvent::Lap
                                                      : ScriptEvent::CheckPoint,
                     block, *scriptBody_,
                     ScriptPlayer(scriptTimeMs_, *scriptBody_));
  InstallScriptTuning(raceClipProgress_.setup);
}

bool ReplayVehicleSimulation::TakeContact(CHmsPhysicalContact &contact) {
  if (scriptBody_ == nullptr || contact.peer == nullptr) {
    return false;
  }
  ++scriptCallsInStep_;
  RaceScriptContact seen;
  seen.material = contact.ownMaterial;
  seen.normal = contact.localImpulseNormal;
  seen.point = contact.localContactPoint;
  seen.speed = contact.localRelativeSpeed;
  seen.replacement = contact.replacement;
  seen.accepted = contact.accepted ? 1u : 0u;
  seen.otherMaterial = contact.peerMaterial;
  const ReplayStaticCorpus *body = race_.FindBody(contact.peer);
  if (body == nullptr) {
    seen.block = RaceScriptContact::UnlistedBlock;
  } else if (body->BlockInstance().has_value()) {
    seen.block = BlockNumber(scripts_->Plan(), *body->BlockInstance());
  } else if (body->Purpose() != StaticScenePurpose::Decoration &&
             body->Purpose() != StaticScenePurpose::Environment) {
    seen.block = RaceScriptContact::UnlistedBlock;
  }
  const u32 wheel = static_cast<u32>(
      vehicle_->car.GetWheelFromSurfaceTree(contact.ContactTree()));
  seen.part = wheel == UINT32_MAX ? 0u : wheel + 1u;

  scriptContact_ = &contact;
  const bool taken = scripts_->Contact(
      seen, *scriptBody_, ScriptPlayer(scriptTimeMs_, *scriptBody_));
  scriptContact_ = nullptr;
  InstallScriptTuning(raceClipProgress_.setup);

  contact.ownMaterial = static_cast<EPlugSurfaceMaterialId>(seen.material);
  contact.localImpulseNormal = seen.normal;
  contact.localContactPoint = seen.point;
  contact.localRelativeSpeed = seen.speed;
  contact.replacement = seen.replacement;
  contact.accepted = seen.accepted != 0u;
  contact.peerMaterial =
      static_cast<EPlugSurfaceMaterialId>(seen.otherMaterial);
  return taken;
}

std::uint32_t
ReplayVehicleSimulation::ContactTreeLetter(bool car,
                                           std::uint32_t index) const {
  const CPlugTree *tree =
      scriptContact_ == nullptr ? nullptr
      : car                     ? scriptContact_->ContactTree()
                                : scriptContact_->PeerCollisionTree();
  const CMwId *id = tree != nullptr ? tree->MwGetId() : nullptr;
  const char *name = id != nullptr ? id->GetString() : nullptr;
  if (name == nullptr || index >= std::strlen(name)) {
    return 0u;
  }
  return static_cast<unsigned char>(name[index]);
}

forevervalidator::scripts::ScriptWaypoint
ReplayVehicleSimulation::PassBlock(std::uint32_t block) {
  passed_ = forevervalidator::scripts::ScriptWaypoint::Nothing;
  const std::vector<std::uint32_t> &placements =
      scripts_->Plan().placementOfNumber;
  if (block < placements.size() &&
      placements[block] != TMUnlimiterScriptBlock::NoPlacement) {
    race_.TriggerWaypoint(placements[block] + 1u);
  }
  return passed_;
}

void ReplayVehicleSimulation::PlaceBlock(std::uint32_t block, bool collides,
                                         const GmIso4 *location) {
  const std::vector<std::uint32_t> &placements =
      scripts_->Plan().placementOfNumber;
  if (block >= placements.size() ||
      placements[block] == TMUnlimiterScriptBlock::NoPlacement) {
    return;
  }
  if (ReplayStaticCorpus *body = race_.BodyOfBlock(placements[block])) {
    body->SetCollision(collides);
    body->SetLocation(location);
  }
}

// Without a checkpoint the game starts the race again, which ends the try.
bool ReplayVehicleSimulation::RespawnByScript(ReplayVehicleBody &body) {
  if (race_.Progress().checkpointCount == 0u ||
      !Respawn(scriptTimeMs_, body)) {
    return false;
  }
  // The car already had the keys of the next tick, which are gone.
  vehicle_->car.ApplyControlInput({});
  return true;
}

const GmIso4 &ReplayVehicleSimulation::SpawnLocation(bool respawn) const {
  return respawn ? race_.RespawnLocation() : race_.PreviousSpawnLocation();
}

void ReplayVehicleSimulation::SetSpawnLocation(bool respawn,
                                               const GmIso4 &location) {
  if (respawn) {
    race_.SetRespawnLocation(location);
  } else {
    race_.SetPreviousSpawnLocation(location);
  }
}

// Installs a setup's tuning with what the scripts wrote over it.
void ReplayVehicleSimulation::InstallScriptTuning(std::uint32_t setup) {
  vehicle_->materials.SetNumbers(scripts_ == nullptr ? nullptr
                                                     : scripts_->Materials());
  const ReplayVehicleTuningDefinition *written =
      scripts_ == nullptr ? nullptr : scripts_->Tuning(setup);
  if (scripts_ != nullptr) {
    scripts_->SetNumbersMayWait(setup != raceClipProgress_.setup);
  }
  if (written == nullptr) {
    vehicle_->tuningContainer.SetActiveTuning(TuningOf(setup));
    return;
  }
  if (scriptTuning_ != nullptr &&
      scriptTuningNumber_ == scripts_->TuningNumber()) {
    vehicle_->tuningContainer.SetActiveTuning(scriptTuning_->tuning);
    return;
  }
  auto tuning = std::make_unique<ClipTuning>();
  tuning->tuning.ResetToDefaults();
  tuning->unusedStruct.ResetSimulationState();
  tuning->installation.Install(*written, tuning->tuning, tuning->unusedStruct);
  vehicle_->tuningContainer.SetActiveTuning(tuning->tuning);
  scriptTuning_ = std::move(tuning);
  scriptTuningNumber_ = scripts_->TuningNumber();
}

bool ReplayVehicleSimulation::RunAction(std::uint32_t action,
                                        std::uint32_t axes,
                                        ReplayVehicleBody &body) {
  const bool hadMagnets = CurrentSetup().magnets;
  RaceCarUpdate update;
  race_clips::Run(raceClips_->Tables(), action, raceClipProgress_,
                  body.Dyna().CurrentState().linearSpeed, update);
  PutCars(update, body);
  const RaceCarSetup &setup = CurrentSetup();
  if (!setup.magnets || !hadMagnets) {
    if ((axes & 1u) != 0u) gravity_.x = setup.gravity.x;
    if ((axes & 2u) != 0u) gravity_.y = setup.gravity.y;
    if ((axes & 4u) != 0u) gravity_.z = setup.gravity.z;
  }
  InstallScriptTuning(raceClipProgress_.setup);
  FinishUpdate(update);
  return update.carChangeCount != 0u;
}

// The cars that take each other's place, and what the last one is like then.
void ReplayVehicleSimulation::PutCars(const RaceCarUpdate &update,
                                      ReplayVehicleBody &body) {
  for (std::uint32_t index = 0u; index < update.carChangeCount; ++index) {
    ChangeCar(update.carChanges[index], body);
  }
  if (update.setup) {
    InstallCurrentSetup();
  }
}

void ReplayVehicleSimulation::FinishUpdate(const RaceCarUpdate &update) {
  if (update.body != RaceCarUpdate::NoBody) {
    UpdateBody(update.body, update.bodyAsOnGround);
  }
  if (update.freeWheeling != ERaceCarFreeWheeling::Stays) {
    vehicle_->car.VehicleFreeWheelingSet(
        update.freeWheeling == ERaceCarFreeWheeling::Starts ? 1 : 0);
  }
}

void ReplayVehicleSimulation::UpdateBodyForScripts(bool asOnGround) {
  InstallScriptTuning(raceClipProgress_.setup);
  UpdateBody(raceClipProgress_.setup,
             asOnGround || raceClips_->bodyAsOnGround);
}

RaceScriptPlayer
ReplayVehicleSimulation::ScriptPlayer(std::uint32_t timeMs,
                                      ReplayVehicleBody &body) const {
  namespace scripts = forevervalidator::scripts;
  RaceScriptPlayer player;
  GmVec3 localSpeed;
  body.Dyna().GetLocalLinearSpeed(localSpeed);
  player.speedKmh =
      localSpeed.z * SceneVehicleMath::SpeedKilometersPerHourScale;
  player.raceTimeMs = static_cast<std::int32_t>(RaceTimeMs(timeMs));
  player.raceState = race_.Progress().raceCompleted ? scripts::RaceFinished
                     : raceStartTimeMs_.has_value() ? scripts::RaceRunning
                                                    : scripts::RaceBeforeStart;
  player.respawnCount = scripts_->RespawnCount();
  player.lap = race_.Progress().completedLapCount;
  player.timeMs = timeMs;
  player.position = body.Dyna().CurrentState().position;
  return player;
}

CSceneVehicleCarTuning &
ReplayVehicleSimulation::ClipTuningOf(std::size_t setup) const {
  std::unique_ptr<ClipTuning> &clipTuning = clipTunings_[setup - 1u];
  if (clipTuning == nullptr) {
    clipTuning = std::make_unique<ClipTuning>();
    clipTuning->tuning.ResetToDefaults();
    clipTuning->unusedStruct.ResetSimulationState();
    clipTuning->installation.Install(raceClips_->setups[setup].tuning,
                                     clipTuning->tuning,
                                     clipTuning->unusedStruct);
  }
  return clipTuning->tuning;
}

CSceneVehicleCarTuning &
ReplayVehicleSimulation::TuningOf(std::size_t setup) noexcept {
  return setup == 0u ? vehicles_.front()->tuning : ClipTuningOf(setup);
}

const CSceneVehicleCarTuning &
ReplayVehicleSimulation::CurrentTuning() const noexcept {
  return raceClipProgress_.setup == 0u
             ? vehicles_.front()->tuning
             : ClipTuningOf(raceClipProgress_.setup);
}

void ReplayVehicleSimulation::InstallCurrentSetup() noexcept {
  InstallSetup(raceClipProgress_.setup);
}

void ReplayVehicleSimulation::InstallSetup(std::size_t number) noexcept {
  const RaceCarSetup &setup = raceClips_->setups[number];
  vehicle_->tuningContainer.SetActiveTuning(TuningOf(number));
  vehicle_->car.SetLinearSpeedCap(setup.linearSpeedCap);
  installedSetup_ = number;
  if (scripts_ != nullptr) {
    scripts_->SetNumbersMayWait(true);
  }
  InstallScale();
}

GmVec3 ReplayVehicleSimulation::CarScale() const noexcept {
  if (!HasRaceClips()) {
    return {1.0f, 1.0f, 1.0f};
  }
  if (scripts_ != nullptr) {
    if (const std::optional<GmVec3> scale = scripts_->CarScale()) {
      return *scale;
    }
  }
  const float scale = CurrentSetup().scale;
  return {scale, scale, scale};
}

void ReplayVehicleSimulation::InstallScale() noexcept {
  if (raceClips_->changesScale) {
    const GmVec3 scale = CarScale();
    SetWheelScale(scale);
    vehicle_->collisionModel.SetScale(scale);
  }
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
void ReplayVehicleSimulation::SetWheelScale(const GmVec3 &scale) noexcept {
  for (u32 index = 0u; index < vehicle_->wheelSizes.size(); ++index) {
    CSceneVehicleCar::SSimulationWheel &wheel = vehicle_->car.WheelAt(index);
    const WheelSize &size = vehicle_->wheelSizes[index];
    wheel.surfaceHandler.SetRestPose(
        wheel.surfaceHandler.RestRotation(),
        {size.restPoint.x * scale.x, size.restPoint.y * scale.y,
         size.restPoint.z * scale.z});
    if (raceClips_->WaitsForStart()) {
      // Only version 2.0, which has the triggers.
      wheel.rollingRadius =
          size.rollingRadius * std::max({scale.x, scale.y, scale.z});
    }
  }
}

void ReplayVehicleSimulation::UpdateBody(std::uint32_t setup,
                                         bool asOnGround) noexcept {
  // Version 2.0 works it out with the wheels of a car of the usual size.
  const bool usualSize =
      raceClips_->changesScale && raceClips_->WaitsForStart();
  if (usualSize) {
    SetWheelScale({1.0f, 1.0f, 1.0f});
  }
  if (setup != raceClipProgress_.setup) {
    InstallScriptTuning(setup);
  }
  vehicle_->car.UpdateBodyFromTuning(asOnGround);
  if (setup != raceClipProgress_.setup) {
    InstallScriptTuning(raceClipProgress_.setup);
  }
  if (usualSize) {
    SetWheelScale(CarScale());
  }
}

std::uint32_t
ReplayVehicleSimulation::RaceTimeMs(std::uint32_t timeMs) const noexcept {
  return raceStartTimeMs_.has_value() && timeMs > *raceStartTimeMs_
             ? timeMs - *raceStartTimeMs_
             : 0u;
}

// The mod turns the gravity once per frame, before it starts clips, by the car
// as the game draws it: between its last two places. The replay does not tell
// when that was, so here it is right at every tick.
void ReplayVehicleSimulation::TurnMagnets(ReplayVehicleBody &body) {
  const RaceCarSetup &setup = CurrentSetup();
  if (setup.magnets) {
    gravity_ = race_clips::MagnetGravity(
        body.Dyna().WriteState().rotation, setup.strongMagnets,
        vehicle_->car.PreviousForwardSpeed(), setup.linearSpeedCap,
        raceClips_->strongMagnetsOf13);
  }
}

void ReplayVehicleSimulation::RunRaceClips(std::uint32_t timeMs,
                                           ReplayVehicleBody &body) {
  // The game gives the car the keys of the next tick before it draws a frame.
  // A car that comes in that frame does not get them.
  missesControls_ = DrawFrame(timeMs, body);
}

bool ReplayVehicleSimulation::DrawFrame(std::uint32_t timeMs,
                                        ReplayVehicleBody &body) {
  if (!ClipsRunNow()) {
    return false;
  }
  TurnMagnets(body);
  ClipChange change;
  AdvanceClips(timeMs, body.Dyna(), change);
  return ChangeByClips(change, body);
}

bool ReplayVehicleSimulation::ClipsRunNow() const noexcept {
  return raceClips_ != nullptr && scripts_ == nullptr &&
         !race_.Progress().raceCompleted &&
         (!raceClips_->WaitsForStart() || raceStartTimeMs_.has_value());
}

void ReplayVehicleSimulation::AdvanceClips(std::uint32_t timeMs,
                                           const CHmsDyna &dyna,
                                           ClipChange &change) {
  const CHmsDyna::CHmsStateDyna &state = dyna.CurrentState();
  GmVec3 localSpeed;
  dyna.GetLocalLinearSpeed(localSpeed);
  change.hadMagnets = CurrentSetup().magnets;
  change.moved = {state.position, state.linearSpeed, state.angularSpeed};
  change.update = raceClips_->Advance(
      {state.rotation, state.position},
      localSpeed.z * SceneVehicleMath::SpeedKilometersPerHourScale,
      RaceTimeMs(timeMs), raceClipProgress_, change.moved);
}

bool ReplayVehicleSimulation::ChangeByClips(const ClipChange &change,
                                            ReplayVehicleBody &body) {
  const RaceCarUpdate &update = change.update;
  CHmsDyna::CHmsStateDyna &state = body.Dyna().CurrentState();
  state.position = change.moved.position;
  state.linearSpeed = change.moved.speed;
  state.angularSpeed = change.moved.spin;
  PutCars(update, body);
  const RaceCarSetup &setup = CurrentSetup();
  if (update.setup && (!setup.magnets || !change.hadMagnets)) {
    gravity_ = setup.gravity;
  }
  FinishUpdate(update);
  return update.carChangeCount != 0u;
}

bool ReplayVehicleSimulation::FindRaceClips(std::uint32_t timeMs,
                                            ReplayVehicleBody &body,
                                            ClipChange &change) {
  if (!ClipsRunNow()) {
    return false;
  }
  AdvanceClips(timeMs, body.Dyna(), change);
  const auto isSame = [](const GmVec3 &left, const GmVec3 &right) {
    return Binary32::HaveSameEncoding(left.x, right.x) &&
           Binary32::HaveSameEncoding(left.y, right.y) &&
           Binary32::HaveSameEncoding(left.z, right.z);
  };
  const CHmsDyna::CHmsStateDyna &state = body.Dyna().CurrentState();
  const RaceCarUpdate &update = change.update;
  return update.setup || update.body != RaceCarUpdate::NoBody ||
         update.carChangeCount != 0u ||
         update.freeWheeling != ERaceCarFreeWheeling::Stays ||
         !isSame(change.moved.position, state.position) ||
         !isSame(change.moved.speed, state.linearSpeed) ||
         !isSame(change.moved.spin, state.angularSpeed);
}

void ReplayVehicleSimulation::ApplyRaceClips(const ClipChange &change,
                                             ReplayVehicleBody &body) {
  missesControls_ = ChangeByClips(change, body);
}

bool ReplayVehicleSimulation::ScriptsRunInStep() const {
  using forevervalidator::scripts::ScriptEvent;
  if (scripts_ == nullptr) {
    return false;
  }
  const RaceScriptPlan &plan = scripts_->Plan();
  return plan.Handles(ScriptEvent::VehicleCollision) ||
         plan.Handles(ScriptEvent::CheckPoint) ||
         plan.Handles(ScriptEvent::Lap) || plan.Handles(ScriptEvent::Finish);
}

bool ReplayVehicleSimulation::ScriptsLeaveStepsAlone() const {
  return scripts_ == nullptr ||
         (!scripts_->NumbersMayWait() && scripts_->Materials() == nullptr &&
          !ScriptsRunInStep());
}

bool ReplayVehicleSimulation::RestoreKeepsState() const {
  return scripts_ == nullptr ||
         (!scripts_->NumbersMayWait() &&
          Binary32::HaveSameEncoding(vehicle_->car.LinearSpeedCap(),
                                     CurrentSetup().linearSpeedCap));
}

bool ReplayVehicleSimulation::HearsInputs() const {
  return scripts_ != nullptr && !race_.IsOver() &&
         raceStartTimeMs_.has_value();
}

bool ReplayVehicleSimulation::RunScriptInput(const ReplayScriptInput &input,
                                             std::uint32_t timeMs,
                                             ReplayVehicleBody &body) {
  RaceScriptInput seen;
  seen.kind = static_cast<std::uint32_t>(input.kind);
  if (input.kind == ReplayScriptInputKind::Steer ||
      input.kind == ReplayScriptInputKind::Gas) {
    seen.analog = -static_cast<float>(input.value) /
                  static_cast<float>(forevervalidator::kAnalogInputScale);
  } else {
    seen.enabled = input.value != 0;
  }
  const bool handled =
      scripts_->Input(seen, body, ScriptPlayer(timeMs, body));
  InstallScriptTuning(raceClipProgress_.setup);
  return handled;
}

void ReplayVehicleSimulation::RunScriptFrames(std::uint32_t timeMs,
                                              ReplayVehicleBody &body,
                                              std::uint32_t frames) {
  if (scripts_ == nullptr || race_.IsOver()) {
    return;
  }
  if (!raceStartTimeMs_.has_value()) {
    if (frames != 0u) {
      scripts_->FrameBeforeStart(body, ScriptPlayer(timeMs, body));
    }
    return;
  }
  for (std::uint32_t frame = 0u; frame < frames; ++frame) {
    TurnMagnets(body);
    scripts_->Frame(body, ScriptPlayer(timeMs, body));
    InstallScriptTuning(raceClipProgress_.setup);
  }
}

void ReplayVehicleSimulation::ResetRaceClips(ReplayVehicleBody &body) {
  raceClips_->Reset(raceClipProgress_);
  ChangeCar(CurrentSetup().car, body);
  gravity_ = CurrentSetup().gravity;
  if (scripts_ != nullptr) {
    scripts_->ForgetCarScale();
  }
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

void ReplayVehicleSimulation::ReleaseCar() {
  vehicle_->car.VehicleBlockSpeedSet(0);
  vehicle_->car.VehicleReset();
  for (u32 index = 0u; index < vehicle_->car.WheelGetCount(); ++index) {
    vehicle_->wheelSurfaces.UpdateLocalIsoFromWheel(
        index, &vehicle_->car.WheelAt(index));
  }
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
    ReleaseCar();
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
    StartScripts(tick, body);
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
  StartScripts(tick, body);
  return result;
}

void ReplayVehicleSimulation::StartScripts(const ReplayControlTick &tick,
                                           ReplayVehicleBody &body) {
  BeginScripts(tick.timeMs, body);
  if (scripts_ != nullptr) {
    scripts_->Initialise(body, tick.timeMs);
  }
}

std::optional<GmIso4> ReplayVehicleSimulation::TakeScriptSpawn(
    const ReplayControlTick &tick) {
  if (scripts_ == nullptr) return std::nullopt;
  const std::optional<GmIso4> spawn = scripts_->KeptSpawn();
  if (spawn.has_value() && tick.actions.establishRaceSpawn) {
    vehicle_->car.EstablishRaceSpawnFrame(*spawn);
    race_.SetInitialSpawnLocation(*spawn);
  }
  return spawn;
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
    ReleaseCar();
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

void ReplayVehicleSimulation::BeginScripts(std::uint32_t timeMs,
                                           ReplayVehicleBody &body) {
  scriptBody_ = &body;
  scriptTimeMs_ = timeMs;
}

void ReplayVehicleSimulation::PrepareStep(
    const ReplayControlTick &tick, ReplayVehicleBody &body) {
  BeginScripts(tick.timeMs, body);
  ApplyTransitionActions(tick, body);
  body.InstallPhysicalParameters(body.CaptureDynaParameters());
  RunStartTriggers(tick, body);
}

void ReplayVehicleSimulation::RunStartTriggers(const ReplayControlTick &tick,
                                               ReplayVehicleBody &body) {
  if (tick.actions.resetAtRaceStart && raceClips_ != nullptr &&
      raceClips_->WaitsForStart()) {
    if (scripts_ != nullptr) {
      BeginScripts(tick.timeMs, body);
      RaceScriptPlayer player = ScriptPlayer(tick.timeMs, body);
      player.raceState = forevervalidator::scripts::RaceBeforeStart;
      scripts_->Event(forevervalidator::scripts::ScriptEvent::Start, body,
                      player);
      // The game lets the car go after the mod told the scripts.
      ReleaseCar();
      body.Item().RefreshCorpusesFromSolid();
    }
    DrawFrame(tick.timeMs, body);
  }
}

bool ReplayVehicleSimulation::Respawn(std::uint32_t timeMs,
                                      ReplayVehicleBody &body) {
  if (!race_.HasRespawnLocation()) {
    return false;
  }

  if (scripts_ != nullptr) {
    scripts_->Respawn(body);
  }
  const bool resetsBefore =
      raceClips_ != nullptr && raceClips_->resetsBeforeRespawn;
  if (resetsBefore) {
    ResetRaceClips(body);
    UpdateBody(0u, raceClips_->bodyAsOnGround);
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
  std::optional<u32> result;
  ReadFinishTimeMs(result);
  return result;
}

void ReplayVehicleSimulation::ReadFinishTimeMs(
    std::optional<u32> &result) const {
  const ReplayRaceProgress &progress = race_.Progress();
  if (progress.raceCompleted) {
    result = progress.lastPrepareTimeMs;
  } else {
    result.reset();
  }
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
    if (scripts_ != nullptr) {
        scripts_->Capture(clone.scripts);
    }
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
        if (scripts_ != nullptr) {
            scripts_->Restore(clone.scripts);
            InstallScriptTuning(raceClipProgress_.setup);
            InstallScale();
        }
        // (a script can have written another than the setup's)
        vehicle_->car.SetLinearSpeedCap(clone.car.linearSpeedCap);
    }
}
