#include "simulation/runtime/replay_vehicle_simulation.h"
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <forevervalidator/input_state.h>

#include "engine/physics/geometry/plug_surface_material_library.h"
#include "simulation/runtime/replay_vehicle_assembly.h"
#include "simulation/runtime/replay_validation_spawn.h"
#include "engine/game/replay_vehicle_dyna_definition.h"
#include "engine/game/trackmania_race.h"
#include "engine/scene/replay_static_scene_corpuses.h"
#include "engine/scene/scene_vehicle_math.h"
ReplayVehicleSimulation::ReplayVehicleSimulation(CTrackManiaRace &race)
    : race_(race) {
  tuning_.ResetToDefaults();
  vehicleStruct_.ResetSimulationState();
  car_.BindWheelSurfaceObserver(wheelSurfaces_);
  race_.BindVehicle(&car_);
  race_.SetWaypointObserver(this);
}

ReplayVehicleSimulation::~ReplayVehicleSimulation() {
  car_.DetachPhysicsItem();
  race_.BindVehicle(nullptr);
  race_.SetWaypointObserver(nullptr);
  wheelSurfaces_.Reset(&car_);
  car_.ClearWheelSurfaceObserver();
}

void ReplayVehicleSimulation::InstallActiveTuning() {
  tuningContainer_.SetActiveTuning(tuning_);
  car_.TuningsSet(&tuningContainer_);
}

void ReplayVehicleSimulation::PrepareRaceClips(const RaceClipPlan &plan) {
  clipTunings_.clear();
  raceClipProgress_ = {};
  gravity_ = RaceCarSetup{}.gravity;
  raceClips_ = plan.Active() ? &plan : nullptr;
  if (raceClips_ == nullptr) {
    return;
  }
  // The first setup is the original car, which tuning_ holds.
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
  scripts_.reset();
  car_.SetContactObserver(nullptr);
  if (plan.scripts != nullptr) {
    scripts_ = std::make_unique<ReplayVehicleScripts>(plan, *this);
    if (plan.scripts->Handles(
            forevervalidator::scripts::ScriptEvent::VehicleCollision)) {
      car_.SetContactObserver(this);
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
      car_.GetWheelFromSurfaceTree(contact.ContactTree()));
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
  return race_.Progress().checkpointCount != 0u &&
         Respawn(scriptTimeMs_, body);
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
  const ReplayVehicleTuningDefinition *written =
      scripts_ == nullptr ? nullptr : scripts_->Tuning(setup);
  if (written == nullptr) {
    tuningContainer_.SetActiveTuning(TuningOf(setup));
    return;
  }
  auto tuning = std::make_unique<ClipTuning>();
  tuning->tuning.ResetToDefaults();
  tuning->unusedStruct.ResetSimulationState();
  tuning->installation.Install(*written, tuning->tuning, tuning->unusedStruct);
  tuningContainer_.SetActiveTuning(tuning->tuning);
  scriptTuning_ = std::move(tuning);
}

void ReplayVehicleSimulation::RunAction(std::uint32_t action,
                                        std::uint32_t axes,
                                        ReplayVehicleBody &body) {
  const bool hadMagnets = CurrentSetup().magnets;
  RaceCarUpdate update;
  race_clips::Run(raceClips_->Tables(), action, raceClipProgress_,
                  body.Dyna().CurrentState().linearSpeed, update);
  if (update.setup) {
    InstallCurrentSetup();
  }
  const RaceCarSetup &setup = CurrentSetup();
  if (!setup.magnets || !hadMagnets) {
    if ((axes & 1u) != 0u) gravity_.x = setup.gravity.x;
    if ((axes & 2u) != 0u) gravity_.y = setup.gravity.y;
    if ((axes & 4u) != 0u) gravity_.z = setup.gravity.z;
  }
  InstallScriptTuning(raceClipProgress_.setup);
  if (update.body != RaceCarUpdate::NoBody) {
    UpdateBody(update.body);
  }
}

void ReplayVehicleSimulation::UpdateBodyForScripts() {
  InstallScriptTuning(raceClipProgress_.setup);
  UpdateBody(raceClipProgress_.setup);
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
ReplayVehicleSimulation::TuningOf(std::uint32_t setup) noexcept {
  return setup == 0u ? tuning_ : clipTunings_[setup - 1u]->tuning;
}

CSceneVehicleCarTuning &ReplayVehicleSimulation::CurrentTuning() noexcept {
  return TuningOf(raceClipProgress_.setup);
}

const CSceneVehicleCarTuning &
ReplayVehicleSimulation::CurrentTuning() const noexcept {
  return raceClipProgress_.setup == 0u
             ? tuning_
             : clipTunings_[raceClipProgress_.setup - 1u]->tuning;
}

void ReplayVehicleSimulation::InstallCurrentSetup() noexcept {
  tuningContainer_.SetActiveTuning(CurrentTuning());
  car_.SetLinearSpeedCap(CurrentSetup().linearSpeedCap);
  if (raceClips_->changesScale) {
    SetWheelScale(CurrentSetup().scale);
    collisionModel_.SetScale(CurrentSetup().scale);
  }
}

// The wheels take their new places at the start of the next step, when the game
// puts each at its rest point less its damper's travel.
void ReplayVehicleSimulation::SetWheelScale(float scale) noexcept {
  for (u32 index = 0u; index < wheelSizes_.size(); ++index) {
    CSceneVehicleCar::SSimulationWheel &wheel = car_.WheelAt(index);
    const WheelSize &size = wheelSizes_[index];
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

void ReplayVehicleSimulation::UpdateBody(std::uint32_t setup) noexcept {
  // Version 2.0 works it out with the wheels of a car of the usual size.
  const bool usualSize =
      raceClips_->changesScale && raceClips_->WaitsForStart();
  if (usualSize) {
    SetWheelScale(1.0f);
  }
  if (setup != raceClipProgress_.setup) {
    InstallScriptTuning(setup);
  }
  car_.UpdateBodyFromTuning();
  if (setup != raceClipProgress_.setup) {
    InstallScriptTuning(raceClipProgress_.setup);
  }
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

// The mod turns the gravity once per frame, before it starts clips, by the car
// as the game draws it: between its last two places. The replay does not tell
// when that was, so here it is right at every tick.
void ReplayVehicleSimulation::TurnMagnets(ReplayVehicleBody &body) {
  const RaceCarSetup &setup = CurrentSetup();
  if (setup.magnets) {
    gravity_ = race_clips::MagnetGravity(
        body.Dyna().WriteState().rotation, setup.strongMagnets,
        car_.PreviousForwardSpeed(), setup.linearSpeedCap,
        raceClips_->strongMagnetsOf13);
  }
}

void ReplayVehicleSimulation::RunRaceClips(std::uint32_t timeMs,
                                           ReplayVehicleBody &body) {
  if (raceClips_ == nullptr || scripts_ != nullptr || race_.Progress().raceCompleted ||
      (raceClips_->WaitsForStart() && !raceStartTimeMs_.has_value())) {
    return;
  }
  CHmsDyna::CHmsStateDyna &state = body.Dyna().CurrentState();
  GmVec3 localSpeed;
  body.Dyna().GetLocalLinearSpeed(localSpeed);
  TurnMagnets(body);
  const bool hadMagnets = CurrentSetup().magnets;
  const RaceCarUpdate update = raceClips_->Advance(
      {state.rotation, state.position},
      localSpeed.z * SceneVehicleMath::SpeedKilometersPerHourScale,
      RaceTimeMs(timeMs), raceClipProgress_, state.linearSpeed);
  if (update.setup) {
    InstallCurrentSetup();
    const RaceCarSetup &setup = CurrentSetup();
    if (!setup.magnets || !hadMagnets) gravity_ = setup.gravity;
  }
  if (update.body != RaceCarUpdate::NoBody) {
    UpdateBody(update.body);
  }
}

void ReplayVehicleSimulation::RunScriptInputs(
    const ReplayControlTick &tick, ReplayVehicleBody &body) {
  if (scripts_ == nullptr || race_.Progress().raceCompleted ||
      !raceStartTimeMs_.has_value()) {
    return;
  }
  for (std::uint32_t index = 0u; index < tick.scriptInputs.count; ++index) {
    const ReplayScriptInput &input = tick.scriptInputs.inputs[index];
    RaceScriptInput seen;
    seen.kind = static_cast<std::uint32_t>(input.kind);
    if (input.kind == ReplayScriptInputKind::Steer ||
        input.kind == ReplayScriptInputKind::Gas) {
      seen.analog = -static_cast<float>(input.value) /
                    static_cast<float>(forevervalidator::kAnalogInputScale);
    } else {
      seen.enabled = input.value != 0;
    }
    scripts_->Input(seen, body, ScriptPlayer(tick.timeMs, body));
    InstallScriptTuning(raceClipProgress_.setup);
  }
}

void ReplayVehicleSimulation::RunScriptFrames(std::uint32_t timeMs,
                                              ReplayVehicleBody &body,
                                              std::uint32_t frames) {
  if (scripts_ == nullptr || race_.Progress().raceCompleted) {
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

void ReplayVehicleSimulation::ResetRaceClips() {
  raceClips_->Reset(raceClipProgress_);
  gravity_ = CurrentSetup().gravity;
  InstallCurrentSetup();
}

void ReplayVehicleSimulation::ApplyControls(
    const ReplayVehicleControlState &controls) {
  car_.ApplyControlInput(
      {controls.lowSpeedGateA, controls.lowSpeedGateB, controls.steering});
}

void ReplayVehicleSimulation::ApplyWheelMaterialFromTuning() {
  CSceneVehicleCarTuning *activeTuning =
      car_.Tunings() != nullptr ? car_.Tunings()->ActiveTuning() : nullptr;
  if (activeTuning == nullptr || activeTuning->contactResponse.singleMaterial >=
                                     EPlugSurfaceMaterialId_Count) {
    return;
  }

  CPlugMaterial *material = PlugSurfaceMaterials().Default(
      activeTuning->contactResponse.singleMaterial);
  if (material == nullptr) {
    return;
  }

  for (u32 index = 0u; index < car_.WheelGetCount(); ++index) {
    CPlugTree *tree = car_.WheelAt(index).surfaceHandler.Tree();
    CPlugSurface *surface = tree != nullptr ? tree->Surface() : nullptr;
    if (surface == nullptr || surface->MaterialCount() != 1u) {
      continue;
    }
    surface->SetMaterialAt(0u, material);
  }
}

std::optional<ReplayDynaParameters>
ReplayVehicleSimulation::BuildDynaParameters() const {
  const u32 wheelCount = car_.WheelGetCount();
  if (wheelCount == 0u) {
    return std::nullopt;
  }
  std::vector<GmVec3> restPoints;
  std::vector<float> rollingRadii;
  for (u32 index = 0u; index < wheelCount; ++index) {
    const CSceneVehicleCar::SSimulationWheel &wheel = car_.WheelAt(index);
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
    car_.EstablishRaceSpawnFrame(initialSpawn);
    race_.SetInitialSpawnLocation(initialSpawn);
  }
  if (tick.actions.enableRaceSimulation) {
    car_.BeginRaceSimulation();
  }
  if (tick.actions.resetAtRaceStart) {
    raceStartTimeMs_ = tick.timeMs;
    car_.SetTurboRouletteTickOrigin(tick.timeMs);
    car_.VehicleBlockSpeedSet(0);
    car_.VehicleReset();
    for (u32 index = 0u; index < car_.WheelGetCount(); ++index) {
      wheelSurfaces_.UpdateLocalIsoFromWheel(index, &car_.WheelAt(index));
    }
  }
}

ReplayVehiclePreparationResult ReplayVehicleSimulation::Start(
    const ReplaySimulationDefinition &definition,
    const ReplayControlTick &tick, ReplayVehicleBody &body,
    bool staticSceneReady) {
  const VehicleSimulationDefinition &vehicleDefinition = definition.vehicle;
  InstallReplayVehicleInitialParameters(vehicleDefinition.initialParameters,
                                        car_);
  car_.SetRaceClock(definition.raceClockMs);
  ApplyControls(tick.controls);
  if (tick.actions.establishRaceSpawn) {
    const GmIso4 initialSpawn = body.CaptureCurrentFrame().Location();
    car_.EstablishRaceSpawnFrame(initialSpawn);
    race_.SetInitialSpawnLocation(initialSpawn);
  }
  if (tick.actions.enableRaceSimulation) {
    car_.BeginRaceSimulation();
  }
  tuningInstallation_.Install(vehicleDefinition.tuning, tuning_,
                              vehicleStruct_);
  InstallReplayVehicleWheels(vehicleDefinition.wheels, car_, vehicleStruct_);
  InstallActiveTuning();
  PrepareRaceClips(definition.raceClips);
  raceStartTimeMs_.reset();
  BeginScripts(tick.timeMs, body);
  if (scripts_ != nullptr) {
    scripts_->Initialise(body, tick.timeMs);
  }

  for (u32 index = 0u; index < car_.WheelGetCount(); ++index) {
    CSceneVehicleCar::SSimulationWheel &wheel = car_.WheelAt(index);
    wheelSurfaces_.BeginWheelFromReplayState(index, &wheel);
    wheel.realTimeState.peerCorpusId = {};
  }
  if (tick.actions.resetAtRaceStart) {
    raceStartTimeMs_ = tick.timeMs;
    car_.SetTurboRouletteTickOrigin(tick.timeMs);
    car_.VehicleBlockSpeedSet(0);
    car_.VehicleReset();
    for (u32 index = 0u; index < car_.WheelGetCount(); ++index) {
      wheelSurfaces_.UpdateLocalIsoFromWheel(index, &car_.WheelAt(index));
    }
  }

  if (staticSceneReady) {
    if (!collisionModel_.Build(vehicleDefinition.collisionModel)) {
      return ReplayVehiclePreparationResult::CollisionModelConstructionFailed;
    }
    std::unique_ptr<CPlugTree> collisionTree = collisionModel_.ReleaseTree();
    if (collisionTree == nullptr) {
      return ReplayVehiclePreparationResult::CollisionTreeUnavailable;
    }
    body.Solid().SetTree(collisionTree.release(), 0);
    wheelSurfaces_.BindCollisionShapes(collisionModel_,
                                       vehicleDefinition.wheels, car_);
  }

  wheelSizes_.clear();
  for (u32 index = 0u; index < car_.WheelGetCount(); ++index) {
    const CSceneVehicleCar::SSimulationWheel &wheel = car_.WheelAt(index);
    wheelSizes_.push_back(
        {wheel.surfaceHandler.RestPoint(), wheel.rollingRadius});
  }

  car_.AttachPhysicsItem(body.Item());
  car_.BindVehicleStruct(vehicleStruct_);
  materials_.Install(car_, vehicleDefinition.materials);
  turboSound_.Install(car_);
  car_.OnEnterScene();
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
    }
    RunRaceClips(tick.timeMs, body);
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
  const bool triggers = raceClips_ != nullptr && raceClips_->WaitsForStart();
  if (triggers) {
    ResetRaceClips();
    UpdateBody(0u);
  }
  const CSceneVehicleCar::SControlInput controls = car_.ControlInput();
  car_.VehicleReset();

  CHmsDyna &dyna = body.Dyna();
  dyna.CurrentState().Reset();
  dyna.WriteState().Reset();
  dyna.TemporaryState().Reset();
  dyna.ClearCollisionReplacements();
  car_.VehicleBlockSpeed2Set(0);

  const std::optional<ReplayDynaParameters> parameters = BuildDynaParameters();
  if (parameters.has_value()) {
    body.InstallDynaParameters(*parameters);
  }
  dyna.SetLocation(race_.RespawnLocation());
  car_.ApplyControlInput(controls);
  if (raceClips_ != nullptr && !triggers) {
    ResetRaceClips();
  }
  RunRaceClips(timeMs, body);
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

void ReplayVehicleSimulation::CaptureRuntimeClone(
        RuntimeClone &clone) const {
    car_.CaptureRuntimeClone(clone.car);
    wheelSurfaces_.CaptureRuntimeClone(clone.wheelSurfaces);
    clone.raceClips = raceClipProgress_;
    clone.carScale = CarScale();
    clone.gravity = gravity_;
    clone.raceStartTimeMs = raceStartTimeMs_;
    if (scripts_ != nullptr) {
        scripts_->Capture(clone.scripts);
    }
}

bool ReplayVehicleSimulation::CanRestoreRuntimeClone(
        const RuntimeClone &clone) const noexcept {
    return (raceClips_ == nullptr ||
            clone.raceClips.setup < raceClips_->setups.size()) &&
           car_.CanRestoreRuntimeClone(clone.car) &&
           wheelSurfaces_.CanRestoreRuntimeClone(
                   clone.wheelSurfaces, car_);
}

void ReplayVehicleSimulation::RestoreRuntimeClone(
        const RuntimeClone &clone) noexcept {
    car_.RestoreRuntimeClone(clone.car);
    wheelSurfaces_.RestoreRuntimeClone(clone.wheelSurfaces, car_);
    if (raceClips_ != nullptr) {
        raceClipProgress_ = clone.raceClips;
        gravity_ = clone.gravity;
        raceStartTimeMs_ = clone.raceStartTimeMs;
        InstallCurrentSetup();
        if (scripts_ != nullptr) {
            scripts_->Restore(clone.scripts);
            InstallScriptTuning(raceClipProgress_.setup);
        }
    }
}
