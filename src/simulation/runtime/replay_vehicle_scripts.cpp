#include "simulation/runtime/replay_vehicle_scripts.h"

#include <algorithm>
#include <cstring>

#include "engine/scene/scene_vehicle_car.h"
#include "simulation/runtime/replay_vehicle_body.h"
#include "simulation/runtime/replay_vehicle_simulation.h"

namespace scripts = forevervalidator::scripts;

// The parts of the car that scripts can see, under the names that the engines
// share.
struct RaceScriptCarAccess {
    const CSceneVehicleCar::SControls &controls;
    const float &linearSpeedCap;
    const CSceneVehicleCar::SFrameHistory &frameHistory;
    const CSceneVehicleCar::SEngine &engine;
    const CSceneVehicleCar::STurbo &turbo;
    const CSceneVehicleCar::SAirControl &airControl;
    const CSceneVehicleCar::SContacts &contacts;
    const CSceneVehicleCar::SRadiusSteeringState &radiusSteering;
    const CSceneVehicleCar::SSlipMemoryState &slipMemory;
    const CSceneVehicleCar::SGearedDriveState &gearedDrive;

    explicit RaceScriptCarAccess(const CSceneVehicleCar &car)
        : controls(car.controls), linearSpeedCap(car.linearSpeedCap),
          frameHistory(car.frameHistory), engine(car.engine),
          turbo(car.turbo), airControl(car.airControl),
          contacts(car.contacts), radiusSteering(car.radiusSteering),
          slipMemory(car.slipMemory), gearedDrive(car.gearedDrive) {}

    static void Block(CSceneVehicleCar &car, bool blocked) {
        car.integration.speedBlocked = blocked;
    }
};

namespace {

// What scripts::ScriptHost asks of a race.
class Race {
public:
    Race(ReplayVehicleSimulation &vehicle, ReplayVehicleBody &body)
        : vehicle_(vehicle), body_(body) {}

    scripts::ScriptField Find(scripts::HostObject object,
                              std::uint32_t offset) {
        switch (object) {
        case scripts::HostObject::Car:
            return scripts::fields::OfCar(RaceScriptCarAccess(vehicle_.Car()),
                                          offset);
        case scripts::HostObject::Dyna:
            return scripts::fields::OfDyna(
                    body_.Dyna().WriteState(), body_.Dyna().CurrentState(),
                    body_.Dyna().TemporaryState(), offset);
        case scripts::HostObject::Wheel: {
            const std::uint32_t number = offset >> scripts::HostIndexShift;
            if (number >= WheelCount()) return {};
            const CSceneVehicleCar::SSimulationWheel &wheel =
                    vehicle_.Car().WheelAt(number);
            return scripts::fields::OfWheel(
                    wheel.realTimeState, wheel.previousPhysicsState,
                    wheel.currentPhysicsState,
                    offset & ((1u << scripts::HostIndexShift) - 1u));
        }
        default: return {};
        }
    }

    std::uint32_t WheelCount() const {
        return static_cast<std::uint32_t>(vehicle_.Car().WheelGetCount());
    }
    std::uint32_t Setup() const { return vehicle_.SetupNumber(); }
    void RunAction(std::uint32_t action) { vehicle_.RunAction(action, body_); }

    scripts::geometry::Vector Gravity() const {
        const GmVec3 &gravity = vehicle_.CurrentSetup().gravity;
        return {gravity.x, gravity.y, gravity.z};
    }
    scripts::ScriptCarBox CarBox() const { return {}; }

    bool Block(bool blocked) {
        RaceScriptCarAccess::Block(vehicle_.Car(), blocked);
        return true;
    }
    bool TriggerWaypoint(std::uint32_t) { return false; }
    bool Respawn() { return false; }
    bool GiveUp() { return false; }
    bool Scale(const scripts::geometry::Vector &) { return false; }
    bool SetSpawnRotation(bool, const scripts::geometry::Matrix &) {
        return false;
    }
    bool SetSpawnPosition(bool, const scripts::geometry::Vector &) {
        return false;
    }

private:
    ReplayVehicleSimulation &vehicle_;
    ReplayVehicleBody &body_;
};

}  // namespace

ReplayVehicleScripts::ReplayVehicleScripts(const RaceClipPlan &plan,
                                           ReplayVehicleSimulation &vehicle)
    : plan_(plan), vehicle_(vehicle), program_(plan.scripts->image.View()),
      tables_(plan.Tables()), memory_(program_.memoryWords, 0u),
      stack_(program_.stackWords, 0u) {}

template <class Action>
void ReplayVehicleScripts::Run(ReplayVehicleBody &body, Action action) {
    if (stopped_) return;
    Race race(vehicle_, body);
    RaceScripts<Race> run(program_, plan_.scripts->facts,
                          plan_.scripts->groups.data(), tables_,
                          memory_.data(), stack_.data(), race);
    stopped_ = !action(run);
}

void ReplayVehicleScripts::Initialise(ReplayVehicleBody &body) {
    respawnCount_ = 0u;
    stopped_ = false;
    Run(body, [](RaceScripts<Race> &run) { return run.Initialise(); });
}

void ReplayVehicleScripts::Frame(ReplayVehicleBody &body,
                                 const RaceScriptPlayer &player) {
    // The place of the car's scene object, which the triggers go by: it is a
    // tick behind its body, as in the recordings.
    const CHmsDyna::CHmsStateDyna &state = body.Dyna().WriteState();
    const GmIso4 car{state.rotation, state.position};
    Run(body, [&](RaceScripts<Race> &run) { return run.Frame(car, player); });
}

void ReplayVehicleScripts::Event(scripts::ScriptEvent event,
                                 ReplayVehicleBody &body,
                                 const RaceScriptPlayer &player) {
    Run(body,
        [&](RaceScripts<Race> &run) { return run.Event(event, player); });
}

void ReplayVehicleScripts::Input(const RaceScriptInput &input,
                                 ReplayVehicleBody &body,
                                 const RaceScriptPlayer &player) {
    Run(body,
        [&](RaceScripts<Race> &run) { return run.Input(input, player); });
}

void ReplayVehicleScripts::Respawn() {
    ++respawnCount_;
    for (const std::uint32_t offset : {scripts::host_memory::TuningChanged,
                                       scripts::host_memory::GravitySet}) {
        *const_cast<std::uint32_t *>(Host(offset)) = 0u;
    }
}

const std::uint32_t *ReplayVehicleScripts::Host(std::uint32_t offset) const {
    return memory_.data() + (plan_.scripts->facts.hostMemory + offset -
                             scripts::MemoryBase) /
                                    4u;
}

const ReplayVehicleTuningDefinition *
ReplayVehicleScripts::Tuning(std::uint32_t setup) {
    const std::uint32_t changed = *Host(scripts::host_memory::TuningChanged);
    if (changed == 0u) return nullptr;
    const scripts::ScriptFacts &facts = plan_.scripts->facts;
    const std::uint32_t *values =
            Host(facts.tunings - facts.hostMemory);
    std::vector<std::uint32_t> of{setup, changed};
    for (std::uint32_t index = 0u; index < facts.tuningCount; ++index) {
        of.push_back((changed >> index & 1u) != 0u ? values[index] : 0u);
    }
    if (of == tuningOf_) return &tuning_;
    tuning_ = plan_.setups[setup].tuning;
    const std::uint32_t *offsets =
            program_.constants +
            (facts.tuningOffsets - scripts::ConstantBase) / 4u;
    for (std::uint32_t index = 0u; index < facts.tuningCount; ++index) {
        if ((changed >> index & 1u) != 0u) {
            WriteTuningWord(offsets[index], values[index], tuning_);
        }
    }
    tuningOf_ = std::move(of);
    return &tuning_;
}

const GmVec3 *ReplayVehicleScripts::Gravity() const {
    if (*Host(scripts::host_memory::GravitySet) == 0u) return nullptr;
    std::memcpy(&gravity_, Host(scripts::host_memory::Gravity),
                sizeof(gravity_));
    return &gravity_;
}

void ReplayVehicleScripts::Capture(RuntimeClone &clone) const {
    const std::uint32_t used = std::min<std::uint32_t>(
            memory_[scripts::ScriptMemory::HeapTop],
            static_cast<std::uint32_t>(memory_.size()));
    clone.memory.assign(memory_.begin(), memory_.begin() + used);
    clone.respawnCount = respawnCount_;
    clone.stopped = stopped_;
}

void ReplayVehicleScripts::Restore(const RuntimeClone &clone) {
    std::copy(clone.memory.begin(), clone.memory.end(), memory_.begin());
    respawnCount_ = clone.respawnCount;
    stopped_ = clone.stopped;
}
