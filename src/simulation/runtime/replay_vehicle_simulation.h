#ifndef TMNF_REPLAY_VEHICLE_SIMULATION_H
#define TMNF_REPLAY_VEHICLE_SIMULATION_H

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "simulation/control/replay_control_timeline.h"
#include "simulation/runtime/replay_simulation_definition.h"
#include "simulation/runtime/replay_vehicle_body.h"
#include "simulation/runtime/replay_vehicle_collision_model.h"
#include "simulation/runtime/replay_vehicle_materials.h"
#include "simulation/runtime/replay_vehicle_tuning_assembly.h"
#include "simulation/runtime/replay_vehicle_turbo_sound.h"
#include "simulation/runtime/replay_vehicle_wheel_surfaces.h"
class CTrackManiaRace;

enum class ReplayVehiclePreparationResult {
    Ready,
    CollisionModelConstructionFailed,
    CollisionTreeUnavailable,
};

class ReplayVehicleSimulation {
public:
    const ReplayVehicleCollisionModel &CollisionModel() const {
        return vehicle_->collisionModel;
    }
    struct RuntimeClone {
        CSceneVehicleCar::RuntimeClone car;
        ReplayVehicleWheelSurfaces::RuntimeClone wheelSurfaces;
        RaceClipProgress raceClips;
        std::uint32_t carNumber = 0u;  // of the setup in raceClips
        float carScale = 1.0f;  // of the setup in raceClips
        GmVec3 gravity{0.0f, -10.0f, 0.0f};
        std::optional<std::uint32_t> raceStartTimeMs;
        bool missesControls = false;
        // For each car that is not in the race now, the setup it was left in.
        std::array<std::uint16_t, MaximumRaceCars> parkedSetups{};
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

    // Of the race, before the car's own factor.
    const GmVec3 &Gravity() const { return gravity_; }

    float CarScale() const {
        return HasRaceClips() ? CurrentSetup().scale : 1.0f;
    }

    // The one that is in the race now: triggers can put another in its place.
    CSceneVehicleCar &Car() { return vehicle_->car; }
    // 0 for the race's own, else one more than in the definition's otherCars.
    std::size_t CarNumber() const;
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
    // The height of the centre of mass of the car with the installed setup.
    float CenterHeight() noexcept;
    void SetWheelScale(float scale) noexcept;
    void UpdateBody() noexcept;
    // Whether another car took the place of the one in the race.
    bool DrawFrame(std::uint32_t timeMs, ReplayVehicleBody &body);
    void ResetRaceClips(ReplayVehicleBody &body);
    CSceneVehicleCarTuning &TuningOf(std::size_t setup) noexcept;
    const CSceneVehicleCarTuning &CurrentTuning() const noexcept;
    void ApplyControls(const ReplayVehicleControlState &controls);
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
    std::vector<std::unique_ptr<ClipTuning>> clipTunings_;
    RaceClipProgress raceClipProgress_{};
    GmVec3 gravity_{0.0f, -10.0f, 0.0f};
    std::optional<std::uint32_t> raceStartTimeMs_;
    bool missesControls_ = false;  // those of the next tick
    CSceneVehicleCar::SControlInput controls_{};  // of this tick
};

#endif
