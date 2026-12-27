#ifndef TMNF_REPLAY_VEHICLE_SIMULATION_H
#define TMNF_REPLAY_VEHICLE_SIMULATION_H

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
    const ReplayVehicleCollisionModel &CollisionModel() const { return collisionModel_; }
    struct RuntimeClone {
        CSceneVehicleCar::RuntimeClone car;
        ReplayVehicleWheelSurfaces::RuntimeClone wheelSurfaces;
        RaceClipProgress raceClips;
        float carScale = 1.0f;  // of the setup in raceClips
        GmVec3 gravity{0.0f, -10.0f, 0.0f};
        std::optional<std::uint32_t> raceStartTimeMs;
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
    // Lets the clip or the triggers at the car's place change it, after every
    // step.
    void RunRaceClips(std::uint32_t timeMs, ReplayVehicleBody &body);
    // Tells the map's scripts what the player did in the tick, before the
    // frame.
    void RunScriptInputs(const ReplayControlTick &tick,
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
    const GmIso4 &SpawnLocation(bool respawn) const;
    void SetSpawnLocation(bool respawn, const GmIso4 &location);

    std::uint32_t SetupNumber() const { return raceClipProgress_.setup; }
    void SetGravity(const GmVec3 &gravity) { gravity_ = gravity; }
    // A parameter set, at once. It gives the gravity a value along x, y or z
    // with the bits 0 to 2 of `axes`.
    void RunAction(std::uint32_t action, std::uint32_t axes,
                   ReplayVehicleBody &body);
    // From the numbers that the scripts have written.
    void UpdateBodyForScripts();
    // Whether the map's scripts did something that is not simulated.
    void SteppedForScripts(ReplayVehicleBody &body) {
        if (scripts_ != nullptr) scripts_->Stepped(body);
    }
    // How often scripts have put the car back since the last call.
    std::uint32_t TakeScriptRespawns() {
        return scripts_ != nullptr ? scripts_->TakeOwnRespawns() : 0u;
    }
    bool ScriptsStopped() const {
        return scripts_ != nullptr && scripts_->Stopped();
    }
    // Of the race, before the car's own factor.
    const GmVec3 &Gravity() const { return gravity_; }

    float CarScale() const {
        return HasRaceClips() ? CurrentSetup().scale : 1.0f;
    }

    CSceneVehicleCar &Car() { return car_; }
    std::optional<ReplayDynaParameters> BuildDynaParameters() const;
    std::optional<u32> FinishTimeMs() const;
    RuntimeClone CaptureRuntimeClone() const;
    void CaptureRuntimeClone(RuntimeClone &clone) const;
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

    void InstallActiveTuning();
    void PrepareRaceClips(const RaceClipPlan &plan);
    void InstallCurrentSetup() noexcept;
    void InstallScriptTuning(std::uint32_t setup);
    // The step that scripts are called in from now on.
    void BeginScripts(std::uint32_t timeMs, ReplayVehicleBody &body);
    RaceScriptPlayer ScriptPlayer(std::uint32_t timeMs,
                                  ReplayVehicleBody &body) const;
    void OnWaypoint(RaceWaypoint waypoint, u32 raceBlockId) override;
    bool TakeContact(CHmsPhysicalContact &contact) override;
    void SetWheelScale(float scale) noexcept;
    // Works the car's body out from a setup.
    void UpdateBody(std::uint32_t setup) noexcept;
    void ResetRaceClips();
    void TurnMagnets(ReplayVehicleBody &body);
    CSceneVehicleCarTuning &TuningOf(std::uint32_t setup) noexcept;
    CSceneVehicleCarTuning &CurrentTuning() noexcept;
    const CSceneVehicleCarTuning &CurrentTuning() const noexcept;
    void ApplyControls(const ReplayVehicleControlState &controls);
    void ApplyTransitionActions(const ReplayControlTick &tick,
                                ReplayVehicleBody &body);
    void ApplyWheelMaterialFromTuning();

    CTrackManiaRace &race_;
    CSceneVehicleCar car_;
    CSceneVehicleCarTuning tuning_;
    CSceneVehicleTunings tuningContainer_;
    CSceneVehicleStruct vehicleStruct_;
    ReplayVehicleTuningInstallation tuningInstallation_;
    const RaceClipPlan *raceClips_ = nullptr;
    std::vector<std::unique_ptr<ClipTuning>> clipTunings_;
    RaceClipProgress raceClipProgress_{};
    std::unique_ptr<ReplayVehicleScripts> scripts_;
    // What scripts need when the game calls them in the middle of a step.
    ReplayVehicleBody *scriptBody_ = nullptr;
    std::uint32_t scriptTimeMs_ = 0u;
    const CHmsPhysicalContact *scriptContact_ = nullptr;
    forevervalidator::scripts::ScriptWaypoint passed_ =
            forevervalidator::scripts::ScriptWaypoint::Nothing;
    // The car with the numbers that scripts wrote, once they did.
    std::unique_ptr<ClipTuning> scriptTuning_;
    GmVec3 gravity_{0.0f, -10.0f, 0.0f};
    std::optional<std::uint32_t> raceStartTimeMs_;
    ReplayVehicleWheelSurfaces wheelSurfaces_;
    ReplayVehicleMaterials materials_;
    ReplayVehicleTurboSound turboSound_;
    ReplayVehicleCollisionModel collisionModel_;
    std::vector<WheelSize> wheelSizes_;  // of the car as it starts
};

#endif
