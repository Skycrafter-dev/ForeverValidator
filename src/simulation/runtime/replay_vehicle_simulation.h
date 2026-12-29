#ifndef TMNF_REPLAY_VEHICLE_SIMULATION_H
#define TMNF_REPLAY_VEHICLE_SIMULATION_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "engine/game/trackmania_race.h"
#include "simulation/control/replay_control_timeline.h"
#include "simulation/runtime/replay_simulation_definition.h"
#include "simulation/runtime/replay_vehicle_body.h"
#include "simulation/runtime/replay_vehicle_collision_model.h"
#include "simulation/runtime/replay_vehicle_materials.h"
#include "simulation/runtime/replay_vehicle_scripts.h"
#include "simulation/runtime/replay_vehicle_tuning_assembly.h"
#include "simulation/runtime/replay_vehicle_turbo_sound.h"
#include "simulation/runtime/replay_vehicle_wheel_surfaces.h"
class CTrackManiaRace;

enum class ReplayVehiclePreparationResult {
    Ready,
    CollisionModelConstructionFailed,
    CollisionTreeUnavailable,
};

class ReplayVehicleSimulation : private RaceWaypointObserver,
                                private CSceneVehicleCarContactObserver {
public:
    const ReplayVehicleCollisionModel &CollisionModel() const {
        return vehicle_->collisionModel;
    }
    struct RuntimeClone {
        CSceneVehicleCar::RuntimeClone car;
        ReplayVehicleWheelSurfaces::RuntimeClone wheelSurfaces;
        RaceClipProgress raceClips;
        std::uint32_t carNumber = 0u;  // of the setup in raceClips
        GmVec3 carScale{1.0f, 1.0f, 1.0f};  // CarScale()
        GmVec3 gravity{0.0f, -10.0f, 0.0f};
        std::optional<std::uint32_t> raceStartTimeMs;
        bool missesControls = false;
        // For each car that is not in the race now, the setup it was left in.
        std::array<std::uint16_t, MaximumRaceCars> parkedSetups{};
        ReplayVehicleScripts::RuntimeClone scripts;
    };
    explicit ReplayVehicleSimulation(CTrackManiaRace &race);
    ~ReplayVehicleSimulation();

    ReplayVehicleSimulation(const ReplayVehicleSimulation &) = delete;
    ReplayVehicleSimulation &operator=(const ReplayVehicleSimulation &) = delete;

    ReplayVehiclePreparationResult Start(
            const ReplaySimulationDefinition &definition,
            const ReplayControlTick &tick,
            ReplayVehicleBody &body,
            bool staticSceneReady);
    void PrepareStep(const ReplayControlTick &tick,
                     ReplayVehicleBody &body);
    // PrepareStep for a race without clips, for a tick that follows another one
    // and only drives.
    void PreparePlainStep(const ReplayControlTick &tick) {
        ApplyControls(tick.controls);
        if (tick.actions.enableRaceSimulation) {
            vehicle_->car.BeginRaceSimulation();
        }
    }
    // Lets the clip or the triggers at the car's place change it, after every
    // step.
    void RunRaceClips(std::uint32_t timeMs, ReplayVehicleBody &body);
    // The same in two parts, for maps without scripts and magnets. The first
    // reads nothing of the car but where its body is and how fast. False if
    // the car stays as it is; then the second is not needed.
    struct ClipChange {
        RaceClipBody moved;
        RaceCarUpdate update;
        bool hadMagnets = false;
    };
    bool FindRaceClips(std::uint32_t timeMs, ReplayVehicleBody &body,
                       ClipChange &change);
    void ApplyRaceClips(const ClipChange &change, ReplayVehicleBody &body);
    // Whether the map's scripts are told what the player does.
    bool HearsInputs() const;
    // Whether a script did what the game would do then in the game's place.
    bool RunScriptInput(const ReplayScriptInput &input, std::uint32_t timeMs,
                        ReplayVehicleBody &body);
    // Maps that are followed frame by frame (RaceClipPlan::scripts): the game
    // runs their scripts and triggers once it has given the car the input of
    // the next tick, and has done a respawn, before that tick's physics.
    void RunScriptFrames(std::uint32_t timeMs, ReplayVehicleBody &body,
                         std::uint32_t frames);
    // The race's time, 0 during the countdown.
    std::uint32_t RaceTimeMs(std::uint32_t timeMs) const noexcept;
    // The triggers the car stands in when `tick` starts the race.
    void RunStartTriggers(const ReplayControlTick &tick,
                          ReplayVehicleBody &body);
    bool Respawn(std::uint32_t timeMs, ReplayVehicleBody &body);
    bool HasRaceClips() const { return raceClips_ != nullptr; }
    bool HasScripts() const { return scripts_ != nullptr; }
    bool HasMagnets() const {
        return raceClips_ != nullptr && raceClips_->hasMagnets;
    }
    // Whether the map's scripts hear contacts or checkpoints, so that they run
    // in the middle of a step, and whether they can change the car's size.
    bool ScriptsRunInStep() const;
    // Whether nothing of theirs can change the car until they run again: they
    // hear nothing of the steps, and the car has the numbers that they wrote,
    // so that putting those in once more at a checkpoint changes nothing. The
    // materials that they write stay in place while their numbers change, so
    // nobody could tell when.
    bool ScriptsLeaveStepsAlone() const;
    // Whether RestoreRuntimeClone of the present state would lead to just that:
    // it gives the car the speed limit of its setup, not one that a script wrote,
    // and at once the numbers that a script wrote and the car still lacks.
    bool RestoreKeepsState() const;
    // Another one for each tuning with numbers that they wrote.
    std::uint32_t ScriptTuningNumber() const {
        return scripts_ != nullptr ? scriptTuningNumber_ : 0u;
    }
    bool ChangesSize() const {
        return raceClips_ != nullptr && raceClips_->changesScale;
    }
    bool ScriptsChangeSize() const {
        return scripts_ != nullptr && raceClips_->changesScale;
    }
    // Counts what the map's scripts were told in the middle of steps, whether
    // they listened or not: the car's tuning is installed again each time.
    const std::uint32_t &ScriptCallsInStep() const {
        return scriptCallsInStep_;
    }
    // Of the setup the car drives with now.
    const RaceCarSetup &CurrentSetup() const {
        return raceClips_->setups[raceClipProgress_.setup];
    }

    // For the map's scripts, while one runs.
    forevervalidator::scripts::ScriptWaypoint PassBlock(std::uint32_t block);
    // Null for a block that stands where the map has it.
    void PlaceBlock(std::uint32_t block, bool collides,
                    const GmIso4 *location);
    // The shape of the contact that a script handles, as text.
    std::uint32_t ContactTreeLetter(bool car, std::uint32_t index) const;
    bool RespawnByScript(ReplayVehicleBody &body);
    void GiveUp() { race_.GiveUp(); }
    bool HasGivenUp() const { return race_.Progress().raceGivenUp; }
    const GmIso4 &SpawnLocation(bool respawn) const;
    void SetSpawnLocation(bool respawn, const GmIso4 &location);
    // Where scripts put the start in an earlier try, which holds for this one.
    std::optional<GmIso4> TakeScriptSpawn(const ReplayControlTick &tick);

    std::uint32_t SetupNumber() const { return raceClipProgress_.setup; }
    void SetGravity(const GmVec3 &gravity) { gravity_ = gravity; }
    // A parameter set, at once. It gives the gravity a value along x, y or z
    // with the bits 0 to 2 of `axes`. Whether another car came.
    bool RunAction(std::uint32_t action, std::uint32_t axes,
                   ReplayVehicleBody &body);
    // From the numbers that the scripts have written.
    void UpdateBodyForScripts(bool asOnGround);
    void SteppedForScripts(ReplayVehicleBody &body) {
        if (scripts_ != nullptr) scripts_->Stepped(body);
    }
    // How often scripts have put the car back since the last call.
    std::uint32_t TakeScriptRespawns() {
        return scripts_ != nullptr ? scripts_->TakeOwnRespawns() : 0u;
    }
    // Whether the map's scripts did something that is not simulated.
    bool ScriptsStopped() const {
        return scripts_ != nullptr && scripts_->Stopped();
    }
    // Of the race, before the car's own factor.
    const GmVec3 &Gravity() const { return gravity_; }

    // By triggers or scripts, along the car's x, y and z.
    GmVec3 CarScale() const noexcept;
    void InstallScale() noexcept;

    // The one that is in the race now: triggers can put another in its place.
    CSceneVehicleCar &Car() { return vehicle_->car; }
    // 0 for the race's own, else one more than in the definition's otherCars.
    std::size_t CarNumber() const;
    std::optional<ReplayDynaParameters> BuildDynaParameters() const;
    std::optional<u32> FinishTimeMs() const;
    // The same into its place: returned in a register, it is stored in two
    // pieces and loaded as one, which waits for both of them.
    void ReadFinishTimeMs(std::optional<u32> &result) const;
    RuntimeClone CaptureRuntimeClone() const;
    void CaptureRuntimeClone(RuntimeClone &clone) const;
    // Whether the car of the clone is the one that drives now.
    bool IsOfThisCar(const RuntimeClone &clone) const noexcept {
        return vehicles_[CarOf(clone)].get() == vehicle_;
    }
    bool CanRestoreRuntimeClone(const RuntimeClone &clone) const noexcept;
    void RestoreRuntimeClone(const RuntimeClone &clone) noexcept;

private:
    // The car as one setup of the race's clips has it.
    struct ClipTuning {
        CSceneVehicleCarTuning tuning;
        ReplayVehicleTuningInstallation installation;
        CSceneVehicleStruct unusedStruct;
    };
    struct WheelSize {
        GmVec3 restPoint;
        float rollingRadius = 0.0f;
    };

    // One of the race's cars with all that belongs to it.
    struct Vehicle {
        ~Vehicle();

        CSceneVehicleCar car;
        CSceneVehicleCarTuning tuning;
        CSceneVehicleTunings tuningContainer;
        CSceneVehicleStruct vehicleStruct;
        ReplayVehicleTuningInstallation tuningInstallation;
        ReplayVehicleWheelSurfaces wheelSurfaces;
        ReplayVehicleMaterials materials;
        ReplayVehicleTurboSound turboSound;
        ReplayVehicleCollisionModel collisionModel;
        std::vector<WheelSize> wheelSizes;  // of the car as it starts
        // While another car is in the race.
        std::unique_ptr<CPlugTree> parkedTree;
    };

    static std::unique_ptr<Vehicle> NewVehicle();
    ReplayVehiclePreparationResult StartVehicle(
            const ReplaySimulationDefinition &definition,
            const VehicleSimulationDefinition &vehicleDefinition,
            const ReplayControlTick &tick,
            ReplayVehicleBody &body,
            bool staticSceneReady);
    // Puts a car in the place of the one in the race, as it was left. The
    // caller gives it its state.
    void Exchange(std::size_t number) noexcept;
    std::size_t CarOf(const RuntimeClone &clone) const noexcept;
    // Turns the car in the race into another one that drives on from there.
    void ChangeCar(std::size_t number, ReplayVehicleBody &body);
    void InstallActiveTuning();
    void PrepareRaceClips(const RaceClipPlan &plan);
    void InstallCurrentSetup() noexcept;
    void InstallSetup(std::size_t number) noexcept;
    void InstallScriptTuning(std::uint32_t setup);
    // The step that scripts are called in from now on.
    void BeginScripts(std::uint32_t timeMs, ReplayVehicleBody &body);
    RaceScriptPlayer ScriptPlayer(std::uint32_t timeMs,
                                  ReplayVehicleBody &body) const;
    void OnWaypoint(RaceWaypoint waypoint, u32 raceBlockId) override;
    bool TakeContact(CHmsPhysicalContact &contact) override;
    // The height of the centre of mass of the car with the installed setup.
    float CenterHeight() noexcept;
    void SetWheelScale(const GmVec3 &scale) noexcept;
    // Works the car's body out from a setup.
    void UpdateBody(std::uint32_t setup, bool asOnGround) noexcept;
    // Whether another car took the place of the one in the race.
    bool DrawFrame(std::uint32_t timeMs, ReplayVehicleBody &body);
    bool ClipsRunNow() const noexcept;
    void AdvanceClips(std::uint32_t timeMs, const CHmsDyna &dyna,
                      ClipChange &change);
    bool ChangeByClips(const ClipChange &change, ReplayVehicleBody &body);
    void PutCars(const RaceCarUpdate &update, ReplayVehicleBody &body);
    void FinishUpdate(const RaceCarUpdate &update);
    void StartScripts(const ReplayControlTick &tick, ReplayVehicleBody &body);
    void ResetRaceClips(ReplayVehicleBody &body);
    void TurnMagnets(ReplayVehicleBody &body);
    CSceneVehicleCarTuning &ClipTuningOf(std::size_t setup) const;
    CSceneVehicleCarTuning &TuningOf(std::size_t setup) noexcept;
    const CSceneVehicleCarTuning &CurrentTuning() const noexcept;
    void ApplyControls(const ReplayVehicleControlState &controls);
    // The race starts: the car is reset and may move.
    void ReleaseCar();
    void ApplyTransitionActions(const ReplayControlTick &tick,
                                ReplayVehicleBody &body);
    void ApplyWheelMaterialFromTuning();

    CTrackManiaRace &race_;
    // The race's own car first.
    std::vector<std::unique_ptr<Vehicle>> vehicles_;
    Vehicle *vehicle_ = nullptr;  // the one in the race
    std::array<std::uint16_t, MaximumRaceCars> parkedSetups_{};
    std::size_t installedSetup_ = 0u;  // of the car in the race
    ReplayVehicleBody *body_ = nullptr;
    const RaceClipPlan *raceClips_ = nullptr;
    // Installed when a car first gets them: a map can have thousands.
    mutable std::vector<std::unique_ptr<ClipTuning>> clipTunings_;
    RaceClipProgress raceClipProgress_{};
    std::unique_ptr<ReplayVehicleScripts> scripts_;
    // What scripts need when the game calls them in the middle of a step.
    ReplayVehicleBody *scriptBody_ = nullptr;
    std::uint32_t scriptTimeMs_ = 0u;
    std::uint32_t scriptCallsInStep_ = 0u;
    const CHmsPhysicalContact *scriptContact_ = nullptr;
    forevervalidator::scripts::ScriptWaypoint passed_ =
            forevervalidator::scripts::ScriptWaypoint::Nothing;
    // The car with the numbers that scripts wrote, once they did.
    std::unique_ptr<ClipTuning> scriptTuning_;
    std::uint32_t scriptTuningNumber_ = 0u;  // ReplayVehicleScripts' of it
    GmVec3 gravity_{0.0f, -10.0f, 0.0f};
    std::optional<std::uint32_t> raceStartTimeMs_;
    bool missesControls_ = false;  // those of the next tick
    CSceneVehicleCar::SControlInput controls_{};  // of this tick
};

#endif
