#include "simulation/runtime/replay_vehicle_scripts.h"

#include <algorithm>
#include <cstring>
#include <optional>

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
    Race(ReplayVehicleScripts &scripts, ReplayVehicleSimulation &vehicle,
         ReplayVehicleBody &body)
        : scripts_(scripts), vehicle_(vehicle), body_(body) {}

    scripts::ScriptField Find(scripts::HostObject object,
                              std::uint32_t offset) {
        switch (object) {
        case scripts::HostObject::Car:
            return scripts::fields::OfCar(
                    RaceScriptCarAccess(vehicle_.Car()),
                    scripts_.CarPlaces(), offset);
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
    bool RunAction(std::uint32_t action, std::uint32_t axes) {
        return vehicle_.RunAction(action, axes, body_);
    }

    void UpdateBody(bool asOnGround) {
        vehicle_.UpdateBodyForScripts(asOnGround);
    }

    scripts::geometry::Vector Gravity() const {
        const GmVec3 &gravity = vehicle_.Gravity();
        return {gravity.x, gravity.y, gravity.z};
    }
    void SetGravity(const scripts::geometry::Vector &gravity) {
        vehicle_.SetGravity({gravity.x, gravity.y, gravity.z});
    }
    scripts::geometry::Vector Size() const {
        const GmVec3 scale = vehicle_.CarScale();
        return {scale.x, scale.y, scale.z};
    }

    bool Block(bool blocked) {
        RaceScriptCarAccess::Block(vehicle_.Car(), blocked);
        return true;
    }
    scripts::ScriptWaypoint TriggerWaypoint(std::uint32_t block) {
        return vehicle_.PassBlock(block);
    }
    std::uint32_t TreeName(bool car, std::uint32_t index) const {
        return vehicle_.ContactTreeLetter(car, index);
    }
    void ChangeBlock(std::uint32_t record) { scripts_.PlaceBlock(record); }
    bool Respawn() {
        if (!vehicle_.RespawnByScript(body_)) return false;
        scripts_.RespawnedByScript();
        return true;
    }
    bool GiveUp() {
        vehicle_.GiveUp();
        return true;
    }
    bool Scale(const scripts::geometry::Vector &scale) {
        // A car of no size at all would count as one without a size of its own.
        if (scale.x == 0.0f && scale.y == 0.0f && scale.z == 0.0f) {
            return false;
        }
        scripts_.SetCarScale({scale.x, scale.y, scale.z});
        vehicle_.InstallScale();
        return true;
    }
    bool SetSpawnRotation(bool respawn,
                          const scripts::geometry::Matrix &rotation) {
        GmIso4 location = vehicle_.SpawnLocation(respawn);
        const float *m = rotation.m;
        // Scripts have the lines of a rotation, the simulation its axes.
        location.rotation = {{m[0], m[3], m[6]},
                             {m[1], m[4], m[7]},
                             {m[2], m[5], m[8]}};
        vehicle_.SetSpawnLocation(respawn, location);
        if (!respawn) scripts_.KeepSpawn(location);
        return true;
    }
    bool SetSpawnPosition(bool respawn,
                          const scripts::geometry::Vector &position) {
        GmIso4 location = vehicle_.SpawnLocation(respawn);
        location.translation = {position.x, position.y, position.z};
        vehicle_.SetSpawnLocation(respawn, location);
        if (!respawn) scripts_.KeepSpawn(location);
        return true;
    }

private:
    ReplayVehicleScripts &scripts_;
    ReplayVehicleSimulation &vehicle_;
    ReplayVehicleBody &body_;
};

}  // namespace

ReplayVehicleScripts::ReplayVehicleScripts(const RaceClipPlan &plan,
                                           ReplayVehicleSimulation &vehicle)
    : plan_(plan), vehicle_(vehicle), program_(plan.scripts->image.View()),
      tables_(plan.Tables()), memory_(program_.memoryWords, 0u),
      stack_(program_.stackWords, 0u) {
    const std::size_t blocks = plan.scripts->placementOfNumber.size();
    for (std::size_t number = 0u; number < blocks; ++number) {
        const std::uint32_t record =
                plan.scripts->facts.blocks +
                static_cast<std::uint32_t>(number) *
                        scripts::block_record::Bytes;
        if (Word(record + scripts::block_record::State) != 0u) {
            changeable_.push_back(record);
        }
    }
}

template <class Action>
void ReplayVehicleScripts::Run(ReplayVehicleBody &body, Action action) {
    if (stopped_ || vehicle_.HasGivenUp()) return;
    numbersMayWait_ = true;
    Race race(*this, vehicle_, body);
    RaceScripts<Race> run(program_, plan_.scripts->facts,
                          plan_.scripts->groups.data(), tables_,
                          memory_.data(), stack_.data(), race);
    runs_ = true;
    stopped_ = !action(run);
    runs_ = false;
}

void ReplayVehicleScripts::Initialise(ReplayVehicleBody &body,
                                      std::uint32_t timeMs) {
    respawnCount_ = 0u;
    stopped_ = false;
    numbersMayWait_ = true;
    if (blocksChanged_) {
        std::fill(memory_.begin(), memory_.end(), 0u);
        PlaceBlocks();
    }
    Run(body, [&](RaceScripts<Race> &run) { return run.Initialise(timeMs); });
    if (plan_.scriptStart != nullptr) TakeVariables(*plan_.scriptStart);
}

void ReplayVehicleScripts::KeepSpawn(const GmIso4 &location) {
    namespace host = scripts::host_memory;
    static_assert(sizeof(location) == 4u * host::SpawnWords);
    *HostToChange(host::SpawnSet) = 1u;
    std::memcpy(HostToChange(host::Spawn), &location, sizeof(location));
}

std::optional<GmIso4> ReplayVehicleScripts::KeptSpawn() const {
    namespace host = scripts::host_memory;
    if (*Host(host::SpawnSet) == 0u) return std::nullopt;
    GmIso4 location;
    std::memcpy(static_cast<void *>(&location), Host(host::Spawn),
                sizeof(location));
    return location;
}

void ReplayVehicleScripts::SetCarScale(const GmVec3 &scale) {
    std::memcpy(HostToChange(scripts::host_memory::CarScale), &scale,
                sizeof(scale));
}

std::optional<GmVec3> ReplayVehicleScripts::CarScale() const {
    GmVec3 scale;
    std::memcpy(&scale, Host(scripts::host_memory::CarScale), sizeof(scale));
    if (scale.x == 0.0f && scale.y == 0.0f && scale.z == 0.0f) {
        return std::nullopt;
    }
    return scale;
}

// What the scripts have themselves: their variables, which come before what
// the race has, and all that they made. The last clip stays in its player,
// where they can see it, but does not play. The player's start stays as well.
void ReplayVehicleScripts::TakeVariables(
        const std::vector<std::uint32_t> &memory) {
    using scripts::ScriptMemory;
    const std::size_t race =
            (plan_.scripts->facts.hostMemory - scripts::MemoryBase) / 4u;
    const std::size_t made = ScriptMemory::HeaderWords + program_.globalWords;
    if (memory.size() < made || memory.size() > memory_.size()) return;
    const std::uint32_t drawn = memory_[ScriptMemory::DrawCount];
    std::copy_n(memory.begin(), race, memory_.begin());
    std::copy(memory.begin() + static_cast<std::ptrdiff_t>(made),
              memory.end(),
              memory_.begin() + static_cast<std::ptrdiff_t>(made));
    memory_[ScriptMemory::DrawCount] = drawn;
    const std::size_t player =
            race + scripts::host_memory::InGameClipPlayer / 4u;
    std::copy_n(memory.begin() + static_cast<std::ptrdiff_t>(player),
                scripts::clip_player::Playing / 4u,
                memory_.begin() + static_cast<std::ptrdiff_t>(player));
    const std::size_t spawn = race + scripts::host_memory::SpawnSet / 4u;
    std::copy_n(memory.begin() + static_cast<std::ptrdiff_t>(spawn),
                1u + scripts::host_memory::SpawnWords,
                memory_.begin() + static_cast<std::ptrdiff_t>(spawn));
}

void ReplayVehicleScripts::FrameBeforeStart(ReplayVehicleBody &body,
                                            const RaceScriptPlayer &player) {
    Run(body, [&](RaceScripts<Race> &run) {
        run.FrameBeforeStart(player);
        return true;
    });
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

bool ReplayVehicleScripts::Input(const RaceScriptInput &input,
                                 ReplayVehicleBody &body,
                                 const RaceScriptPlayer &player) {
    bool handled = false;
    Run(body, [&](RaceScripts<Race> &run) {
        return run.Input(input, player, &handled);
    });
    return handled;
}

void ReplayVehicleScripts::Waypoint(scripts::ScriptEvent event,
                                    std::uint32_t block,
                                    ReplayVehicleBody &body,
                                    const RaceScriptPlayer &player) {
    Run(body, [&](RaceScripts<Race> &run) {
        return run.Waypoint(event, block, player);
    });
}

bool ReplayVehicleScripts::Contact(RaceScriptContact &contact,
                                   ReplayVehicleBody &body,
                                   const RaceScriptPlayer &player) {
    bool handled = false;
    Run(body, [&](RaceScripts<Race> &run) {
        return run.Contact(contact, player, &handled);
    });
    return handled;
}

void ReplayVehicleScripts::Stepped(ReplayVehicleBody &body) {
    Race race(*this, vehicle_, body);
    const CHmsDyna::CHmsStateDyna &before = body.Dyna().WriteState();
    RaceScripts<Race>(program_, plan_.scripts->facts,
                      plan_.scripts->groups.data(), tables_, memory_.data(),
                      stack_.data(), race)
            .Stepped(before.rotation, before.position);
}

void ReplayVehicleScripts::Respawn(ReplayVehicleBody &body) {
    ++respawnCount_;
    numbersMayWait_ = true;
    Race race(*this, vehicle_, body);
    RaceScripts<Race>(program_, plan_.scripts->facts,
                      plan_.scripts->groups.data(), tables_, memory_.data(),
                      stack_.data(), race)
            .Respawned();
    *const_cast<std::uint32_t *>(Host(scripts::host_memory::TuningChanged)) =
            0u;
}

std::uint32_t ReplayVehicleScripts::Word(std::uint32_t address) const {
    return address < scripts::ConstantBase
            ? memory_[(address - scripts::MemoryBase) / 4u]
            : program_.constants[(address - scripts::ConstantBase) / 4u];
}

void ReplayVehicleScripts::PlaceBlock(std::uint32_t record) {
    const std::uint32_t number = Word(record + scripts::block_record::Number);
    const std::uint32_t state = Word(record + scripts::block_record::State);
    const std::uint32_t changed = Word(state);
    blocksChanged_ = blocksChanged_ || changed != 0u;
    std::optional<GmIso4> location;
    if ((changed & scripts::block_state::MovedBit) != 0u) {
        float values[12];
        for (std::uint32_t index = 0u; index < 12u; ++index) {
            const std::uint32_t word =
                    Word(state + scripts::block_state::Location + index * 4u);
            std::memcpy(&values[index], &word, sizeof(word));
        }
        location = GmIso4{{{values[0], values[3], values[6]},
                           {values[1], values[4], values[7]},
                           {values[2], values[5], values[8]}},
                          {values[9], values[10], values[11]}};
    }
    const bool collides =
            ((Word(record + scripts::block_record::Applied) &
              scripts::BlockHasNoCollision) != 0u) ==
            ((changed & scripts::block_state::CollisionBit) != 0u);
    vehicle_.PlaceBlock(number, collides, location ? &*location : nullptr);
}

void ReplayVehicleScripts::PlaceBlocks() {
    blocksChanged_ = false;
    for (const std::uint32_t record : changeable_) PlaceBlock(record);
}

const std::uint32_t *ReplayVehicleScripts::Host(std::uint32_t offset) const {
    return memory_.data() + (plan_.scripts->facts.hostMemory + offset -
                             scripts::MemoryBase) /
                                    4u;
}

std::optional<ReplayTuningCurveDefinition> ReplayVehicleScripts::Curve(
        std::uint32_t object) const {
    if (object == 0u) return std::nullopt;
    ReplayTuningCurveDefinition curve;
    curve.interpolation =
            Word(object + scripts::curve_object::Interpolation) == 1u
                    ? ReplayTuningCurveInterpolation::Constant
                    : ReplayTuningCurveInterpolation::Linear;
    const std::uint32_t pairs = Word(object + scripts::curve_object::Pairs);
    curve.keys.resize(Word(pairs));
    for (std::uint32_t index = 0u; index < curve.keys.size(); ++index) {
        const std::uint32_t at = Word(pairs + 4u) + index * 8u;
        const std::uint32_t words[2] = {Word(at), Word(at + 4u)};
        std::memcpy(&curve.keys[index].position, &words[0], sizeof(float));
        std::memcpy(&curve.keys[index].value, &words[1], sizeof(float));
    }
    return curve;
}

const std::uint32_t *ReplayVehicleScripts::Materials() const {
    if (*Host(scripts::host_memory::MaterialsChanged) == 0u) return nullptr;
    const scripts::ScriptFacts &facts = plan_.scripts->facts;
    return Host(facts.materials - facts.hostMemory);
}

const ReplayVehicleTuningDefinition *
ReplayVehicleScripts::Tuning(std::uint32_t setup) {
    const std::uint32_t changed = *Host(scripts::host_memory::TuningChanged);
    if (changed == 0u) return nullptr;
    const scripts::ScriptFacts &facts = plan_.scripts->facts;
    const std::uint32_t *values =
            Host(facts.tunings - facts.hostMemory);
    std::vector<std::uint32_t> &of = nextTuningOf_;
    of.assign({setup, changed});
    for (std::uint32_t index = 0u; index < facts.tuningCount; ++index) {
        const bool own = (changed >> index & 1u) != 0u;
        of.push_back(own ? values[index] : 0u);
        if (!own || index < facts.firstCurve || values[index] == 0u) continue;
        const std::uint32_t pairs =
                Word(values[index] + scripts::curve_object::Pairs);
        const std::uint32_t count = Word(pairs);
        of.push_back(Word(values[index] + scripts::curve_object::Interpolation));
        of.push_back(count);
        for (std::uint32_t word = 0u; word < count * 2u; ++word) {
            of.push_back(Word(Word(pairs + 4u) + word * 4u));
        }
    }
    if (of == tuningOf_) return &tuning_;
    tuning_ = plan_.setups[setup].tuning;
    const std::uint32_t *offsets =
            program_.constants +
            (facts.tuningOffsets - scripts::ConstantBase) / 4u;
    for (std::uint32_t index = 0u; index < facts.tuningCount; ++index) {
        if ((changed >> index & 1u) == 0u) continue;
        if (index < facts.firstCurve) {
            WriteTuningWord(offsets[index], values[index], tuning_);
        } else {
            *TuningCurve(offsets[index], tuning_) = Curve(values[index]);
        }
    }
    tuningOf_.swap(of);
    ++tuningNumber_;
    return &tuning_;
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
    numbersMayWait_ = true;
    respawnCount_ = clone.respawnCount;
    ownRespawns_ = 0u;
    stopped_ = clone.stopped;
    bool changed = blocksChanged_;
    for (std::size_t index = 0u; index < changeable_.size() && !changed;
         ++index) {
        changed = Word(Word(changeable_[index] +
                            scripts::block_record::State)) != 0u;
    }
    if (changed) PlaceBlocks();
}
