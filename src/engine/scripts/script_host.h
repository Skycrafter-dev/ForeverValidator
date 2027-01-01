#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_HOST_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_HOST_H

#include <cmath>
#include <cstdint>

#include "engine/scripts/script_facts.h"
#include "engine/scripts/script_fields.h"
#include "engine/scripts/script_geometry.h"
#include "engine/scripts/script_host_address.h"
#include "engine/scripts/script_interface.h"
#include "engine/scripts/script_library.h"
#include "engine/scripts/script_machine.h"
#include "engine/scripts/script_math.h"
#include "engine/scripts/script_tuning.h"

// What the mod offers to scripts of the race, the same for every engine. The
// addresses in comments are those of TMUnlimiter 2.0.7.
namespace forevervalidator::scripts {

// What came of a block that a script used as a checkpoint or finish.
enum class ScriptWaypoint : std::uint32_t {
    NotSimulated,
    Nothing,
    CheckPoint,
    Lap,
    Finish,
};

// `Race` is the engine's:
//   ScriptField Find(HostObject, std::uint32_t offset)
//       of the car, its body and its wheels (the offset holds the number)
//   std::uint32_t WheelCount()
//   void UpdateBody(bool asOnGround)
//       from the numbers of the car's tuning as they are now
//   geometry::Vector Gravity(), void SetGravity(const geometry::Vector &)
//   geometry::Vector Size()
//       of the car, a factor for each axis
//   bool Block(bool blocked)
//   bool RunAction(std::uint32_t set, std::uint32_t axes)
//       a parameter set, and the axes of the gravity that it gives a value.
//       Whether another car came
//   std::uint32_t Setup()
//       the race's setup of the car now
//   ScriptWaypoint TriggerWaypoint(std::uint32_t block)
//       the number of the block in the map's list
//   std::uint32_t TreeName(bool car, std::uint32_t index)
//       the shape of the collision, letter by letter, 0 behind the last
//   void ChangeBlock(std::uint32_t record)
//       the block_state of the block with this block_record is another one
//   bool Respawn(), GiveUp()
//   bool Scale(const geometry::Vector &)
//   bool SetSpawnRotation(bool respawn, const geometry::Matrix &)
//   bool SetSpawnPosition(bool respawn, const geometry::Vector &)
// The ones that return a bool return false for what they do not simulate.
template <class Race>
class ScriptHost {
public:
    FV_SCRIPT_HD ScriptHost(const ScriptProgram &program,
                            const ScriptFacts &facts, ScriptMemory memory,
                            Race &race)
        : program_(program), facts_(facts), memory_(memory), race_(race) {}
    ScriptHost(const ScriptHost &) = delete;
    ScriptHost &operator=(const ScriptHost &) = delete;

    FV_SCRIPT_HD bool Load(std::uint32_t address, std::uint32_t *word) {
        const ScriptField field = Find(address);
        switch (field.kind) {
        case ScriptField::Kind::None:
            unknown_ = true;
            return false;
        case ScriptField::Kind::Word:
            *word = *static_cast<const std::uint32_t *>(field.place);
            return true;
        case ScriptField::Kind::Flag:
            *word = *static_cast<const bool *>(field.place) ? 1u : 0u;
            return true;
        case ScriptField::Kind::Value: *word = field.value; return true;
        }
        return false;
    }

    FV_SCRIPT_HD bool Store(std::uint32_t address, std::uint32_t bytes,
                            std::uint32_t word) {
        const ScriptField field = Find(address & ~3u);
        if (field.writable && field.kind == ScriptField::Kind::Flag) {
            *static_cast<bool *>(field.place) = (word & 0xffu) != 0u;
            return true;
        }
        if (field.writable && field.kind == ScriptField::Kind::Word) {
            std::uint32_t &place = *static_cast<std::uint32_t *>(field.place);
            if (bytes == 4u) {
                place = word;
            } else {
                const std::uint32_t shift = (address & 3u) * 8u;
                const std::uint32_t mask = ((1u << (bytes * 8u)) - 1u) << shift;
                place = (place & ~mask) | (word << shift & mask);
            }
            if (HostObjectOf(address) == HostObject::Tuning) {
                KeepTuning(HostOffsetOf(address));
            } else if (HostObjectOf(address) == HostObject::Material) {
                *memory_.At(facts_.hostMemory +
                            host_memory::MaterialsChanged) = 1u;
            }
            return true;
        }
        unknown_ = true;
        return false;
    }

    FV_SCRIPT_HD void PlayClip(std::uint32_t player, std::uint32_t clip) {
        *memory_.At(player + clip_player::Clip) = clip;
        *memory_.At(player + clip_player::Time) = 0u;
        *memory_.At(player + clip_player::Speed) = math::BitsOf(1.0f);
        ++*memory_.At(facts_.hostMemory + host_memory::Frames);
        *memory_.At(player + clip_player::Playing) =
                ++*memory_.At(facts_.hostMemory + host_memory::ClipStarts);
    }

    // A script read or changed something that is not simulated.
    FV_SCRIPT_HD bool MetUnknown() const { return unknown_; }

    template <class Machine>
    FV_SCRIPT_HD void Call(Machine &machine, std::uint32_t function,
                           std::uint32_t type) {
        ScriptLibrary<Machine> library(machine);
        const HostFunction called = static_cast<HostFunction>(function);
        if (!library.Call(called, type)) CallRace(machine, called);
    }

    // For a digest (script_digest.h).
    FV_SCRIPT_HD std::uint32_t Wheels() { return race_.WheelCount(); }
    FV_SCRIPT_HD std::uint32_t AnyReal(std::uint32_t low, std::uint32_t high) {
        return math::BitsOf(ScriptLibrary<ScriptMachine<ScriptHost>>::AnyBetween(
                memory_, math::FloatOf(low), math::FloatOf(high)));
    }
    FV_SCRIPT_HD bool ScaleCar(std::uint32_t x, std::uint32_t y,
                               std::uint32_t z) {
        return race_.Scale(geometry::Vector{math::FloatOf(x), math::FloatOf(y),
                                            math::FloatOf(z)});
    }

    // What a function gives that looks something up and changes nothing but the
    // place in the random numbers: scripts ask such things in every loop, and a
    // graphics card answers them without the call. None: it is to be called.
    // first, second: what the script pushed last.
    FV_SCRIPT_HD HostAnswer Answer(HostFunction function, std::uint32_t first,
                                   std::uint32_t second,
                                   std::uint32_t *answer) {
        HostObject object = HostObject::Player;
        std::uint32_t index = 0u;
        switch (function) {
        case F::MathRandUintUint:
            *answer = AnyNumber(first, second);
            return HostAnswer::Number;
        case F::RaceGetPlayingPlayer:
        case F::PhysicalContactGetPlayer: break;
        case F::PlayerGetVehicleCar: object = HostObject::Car; break;
        case F::VehicleCarGetHmsDyna: object = HostObject::Dyna; break;
        case F::VehicleCarGetCarTunings: object = HostObject::Tunings; break;
        case F::VehicleCarGetWheel:
            object = HostObject::Wheel;
            index = second;
            break;
        case F::VehicleCarGetWheelCount: object = HostObject::Count; break;
        case F::TuningsGetTuningFromIndex:
            if (second != 0u) return HostAnswer::None;
            object = HostObjectOf(first) == HostObject::ModelTunings
                             ? HostObject::ModelTuning
                             : HostObject::Tuning;
            break;
        default: return HostAnswer::None;
        }
        if (first == 0u) return HostAnswer::None;
        const bool several = object == HostObject::Wheel;
        if (object == HostObject::Count) {
            *answer = race_.WheelCount();
            return HostAnswer::Number;
        }
        *answer = several && index >= race_.WheelCount()
                          ? 0u
                          : HostAddress(object, index);
        return HostAnswer::Object;
    }

    // The numbers a parameter set gives a value are no longer the scripts'.
    FV_SCRIPT_HD bool RunSet(std::uint32_t set) {
        std::uint32_t *host = memory_.At(facts_.hostMemory);
        const std::uint32_t given = Constant(facts_.tuningsOfSets + set * 4u);
        host[host_memory::TuningChanged / 4u] &= ~given;
        const bool other =
                race_.RunAction(set, given / host_memory::SetsGravityX);
        if ((given & host_memory::ResetsMaterials) != 0u) ForgetMaterials();
        // Another car comes with its own numbers.
        if (other) {
            host[host_memory::TuningChanged / 4u] = 0u;
            ForgetMaterials();
        }
        host[host_memory::Setup / 4u] = race_.Setup();
        SwitchBlocks(set);
        return other;
    }

    // The car has its own materials again.
    FV_SCRIPT_HD void ForgetMaterials() {
        *memory_.At(facts_.hostMemory + host_memory::MaterialsCar) = 0u;
        *memory_.At(facts_.hostMemory + host_memory::MaterialsChanged) = 0u;
    }

private:
    using F = HostFunction;

    FV_SCRIPT_CALL std::uint32_t AnyNumber(std::uint32_t low,
                                           std::uint32_t high) {
        return ScriptLibrary<ScriptMachine<ScriptHost>>::AnyBetween(memory_, low,
                                                                    high);
    }

    FV_SCRIPT_HD void SwitchBlocks(std::uint32_t set) {
        const std::uint32_t list = facts_.blocksOfSets + set * 8u;
        const std::uint32_t count = Constant(list);
        std::uint32_t at = Constant(list + 4u);
        for (std::uint32_t index = 0u; index < count;
             ++index, at += block_switch::Bytes) {
            const std::uint32_t block = Constant(at + block_switch::Block);
            const std::uint32_t bit = Constant(at + block_switch::Bit);
            const std::uint32_t off = bit == block_state::CollisionBit
                                              ? BlockHasNoCollision
                                              : BlockIsInvisible;
            const bool isOn =
                    (Constant(block + block_record::Applied) & off) == 0u;
            std::uint32_t *changed =
                    memory_.At(Constant(block + block_record::State));
            const std::uint32_t before = *changed;
            *changed = (Constant(at + block_switch::On) != 0u) != isOn
                               ? before | bit
                               : before & ~bit;
            if (*changed != before && bit == block_state::CollisionBit) {
                race_.ChangeBlock(block);
            }
        }
    }

    FV_SCRIPT_HD ScriptField Memory(std::uint32_t offset, bool writable) {
        ScriptField field;
        field.kind = ScriptField::Kind::Word;
        field.writable = writable;
        field.place = memory_.At(facts_.hostMemory + offset);
        return field;
    }

    FV_SCRIPT_HD ScriptField Find(std::uint32_t address) {
        const std::uint32_t offset = HostOffsetOf(address);
        switch (HostObjectOf(address)) {
        case HostObject::Player: return Player(offset);
        case HostObject::Tuning: return Tuning(offset, true);
        case HostObject::ModelTuning: return Tuning(offset, false);
        case HostObject::Material: return Material(offset);
        case HostObject::Car:
            if (offset == LightTrailsOffset) {
                return Memory(host_memory::LightTrails, true);
            }
            break;
        default: break;
        }
        return race_.Find(HostObjectOf(address), offset);
    }

    FV_SCRIPT_HD ScriptField Player(std::uint32_t offset) {
        switch (offset) {
        case 688u: return Memory(host_memory::RaceTime, false);
        case 708u: return Memory(host_memory::RespawnCount, false);
        case 724u: return Memory(host_memory::StuntsScore, false);
        case 788u: return Memory(host_memory::RaceState, false);
        case 824u: return Memory(host_memory::Lap, false);
        case 832u: return Memory(host_memory::DisplaySpeed, false);
        default: return {};
        }
    }

    FV_SCRIPT_HD std::uint32_t Constant(std::uint32_t address) const {
        return program_.constants[(address - ConstantBase) / 4u];
    }
    FV_SCRIPT_HD std::uint32_t TuningNumber(std::uint32_t offset) const {
        std::uint32_t number = 0u;
        while (number < facts_.tuningCount &&
               Constant(facts_.tuningOffsets + number * 4u) != offset) {
            ++number;
        }
        return number;
    }
    // The value of a number in the setup the car has, or what a script wrote
    // over it.
    FV_SCRIPT_HD ScriptField Tuning(std::uint32_t offset, bool ofCar) {
        const std::uint32_t number = TuningNumber(offset);
        if (number == facts_.tuningCount) return {};
        if (ofCar && number >= facts_.firstCurve) SyncCurve(number);
        const std::uint32_t *host = memory_.At(facts_.hostMemory);
        const bool changed =
                (host[host_memory::TuningChanged / 4u] >> number & 1u) != 0u;
        ScriptField field;
        field.kind = ScriptField::Kind::Word;
        field.writable = ofCar;
        std::uint32_t *kept = memory_.At(facts_.tunings) + number;
        if (ofCar && changed) {
            field.place = kept;
            return field;
        }
        const std::uint32_t setup =
                ofCar ? host[host_memory::Setup / 4u] : 0u;
        std::uint32_t value = TuningValue(setup, number);
        if (!ofCar) return fields::Value(value);
        if (value != 0u && number >= facts_.firstCurve) {
            value = CarCurve(number) + car_curve::Object;
        }
        *kept = value;
        field.place = kept;
        return field;
    }
    FV_SCRIPT_HD void KeepTuning(std::uint32_t offset) {
        *memory_.At(facts_.hostMemory + host_memory::TuningChanged) |=
                1u << TuningNumber(offset);
    }

    FV_SCRIPT_HD std::uint32_t TuningValue(std::uint32_t setup,
                                           std::uint32_t number) const {
        return Constant(facts_.tuningValues +
                        (setup * facts_.tuningCount + number) * 4u);
    }

    // ---- The car's materials ----------------------------------------------

    // The number of the car now, and among the constants its materials.
    FV_SCRIPT_HD std::uint32_t CarNumber() {
        const std::uint32_t setup =
                *memory_.At(facts_.hostMemory + host_memory::Setup);
        return Constant(facts_.carOfSetups + setup * 4u);
    }
    FV_SCRIPT_HD std::uint32_t MaterialRecord() {
        return Constant(facts_.materialsOfCars + CarNumber() * 4u);
    }

    FV_SCRIPT_HD ScriptField Material(std::uint32_t offset) {
        const std::uint32_t number = offset >> HostIndexShift;
        const std::uint32_t word =
                vehicle_material::WordAt(offset & ((1u << HostIndexShift) - 1u));
        const std::uint32_t record = MaterialRecord();
        const std::uint32_t count = Constant(record);
        if (number >= count || word == vehicle_material::Words) return {};
        std::uint32_t *kept = memory_.At(facts_.materials);
        std::uint32_t &from =
                *memory_.At(facts_.hostMemory + host_memory::MaterialsCar);
        if (from != CarNumber() + 1u) {
            from = CarNumber() + 1u;
            const std::uint32_t words = count * vehicle_material::Words;
            for (std::uint32_t one = 0u; one < words; ++one) {
                kept[one] = Constant(record + (1u + count + one) * 4u);
            }
        }
        ScriptField field;
        field.kind = ScriptField::Kind::Word;
        field.writable = true;
        field.place = kept + number * vehicle_material::Words + word;
        return field;
    }

    // ---- Curves ----------------------------------------------------------

    FV_SCRIPT_HD std::uint32_t CarCurve(std::uint32_t number) const {
        return facts_.curves + (number - facts_.firstCurve) * car_curve::Bytes;
    }

    // Gives a curve of the car that no script has changed the content that it
    // has in the car's setup.
    FV_SCRIPT_HD void SyncCurve(std::uint32_t number) {
        const std::uint32_t *host = memory_.At(facts_.hostMemory);
        if ((host[host_memory::TuningChanged / 4u] >> number & 1u) != 0u) {
            return;
        }
        const std::uint32_t setup = host[host_memory::Setup / 4u];
        const std::uint32_t at = CarCurve(number);
        std::uint32_t &from = *memory_.At(at + car_curve::Setup);
        if (from == setup + 1u) return;
        from = setup + 1u;
        std::uint32_t *object = memory_.At(at + car_curve::Object);
        std::uint32_t *pairs = memory_.At(at + car_curve::Pairs);
        memory_.Free(pairs[1]);
        object[0] = facts_.curveClass + 1u;
        object[1] = 1u << 30u;  // The car keeps it.
        object[curve_object::Pairs / 4u] = at + car_curve::Pairs;
        pairs[0] = pairs[1] = pairs[2] = 0u;
        const std::uint32_t source = TuningValue(setup, number);
        if (source == 0u) return;
        object[curve_object::Interpolation / 4u] =
                Constant(source + curve_object::Interpolation);
        const std::uint32_t list = Constant(source + curve_object::Pairs);
        const std::uint32_t count = Constant(list);
        const std::uint32_t values =
                count == 0u ? 0u : memory_.Allocate(count * 8u);
        if (values == 0u) return;
        pairs[0] = pairs[2] = count;
        pairs[1] = values;
        const std::uint32_t words = Constant(list + 4u);
        for (std::uint32_t index = 0u; index < count * 2u; ++index) {
            memory_.At(values)[index] = Constant(words + index * 4u);
        }
    }

    FV_SCRIPT_HD void CurveChanged(std::uint32_t curve) {
        for (std::uint32_t number = facts_.firstCurve;
             number < facts_.tuningCount; ++number) {
            const std::uint32_t own = CarCurve(number);
            if (own + car_curve::Object == curve) {
                *memory_.At(own + car_curve::Setup) = 0u;
            }
            if (memory_.At(facts_.tunings)[number] == curve) {
                *memory_.At(facts_.hostMemory + host_memory::TuningChanged) |=
                        1u << number;
            }
        }
    }

    template <class Machine>
    FV_SCRIPT_CALL void Curve(Machine &m, HostFunction function) {
        if (function == F::FuncKeysRealNew) {
            m.ReturnObject(m.NewWholeObject(facts_.curveClass));
            return;
        }
        const std::uint32_t curve = m.Argument(0u);
        if (curve == 0u) {
            m.Raise();
            return;
        }
        for (std::uint32_t number = facts_.firstCurve;
             number < facts_.tuningCount; ++number) {
            SyncCurve(number);
        }
        const std::uint32_t list = m.Load(curve + curve_object::Pairs);
        const std::uint32_t count = m.Load(list);
        const std::uint32_t pair =
                program_.types[program_.members[program_.classes[
                        facts_.curveClass].firstMember].type].element;
        const std::uint32_t number =
                m.Argument(function == F::FuncKeysRealGetPair ? 2u : 1u);
        switch (function) {
        case F::FuncKeysRealGetPairCount: m.Return(count); return;
        case F::FuncKeysRealGetPair:
            if (number >= count) {
                m.Raise();
            } else {
                m.Copy(m.Argument(1u), m.Load(list + 4u) + number * 8u, 8u);
            }
            return;
        case F::FuncKeysRealAddPair: {
            const std::uint32_t added = m.OpenList(pair, list, count);
            m.Store(added, 4u, 0u);
            m.Store(added + 4u, 4u, 0u);
            m.Return(count + 1u);
            break;
        }
        case F::FuncKeysRealSetPair:
            if (number >= count) {
                m.Raise();
                return;
            }
            m.Copy(m.Load(list + 4u) + number * 8u, m.Argument(2u), 8u);
            break;
        case F::FuncKeysRealRemovePair:
            if (number >= count) {
                m.Raise();
                return;
            }
            m.CloseList(pair, list, number, 1u);
            break;
        case F::FuncKeysRealAssign:
            m.AssignObject(facts_.curveClass, curve, m.Argument(1u));
            m.Return(curve);
            break;
        default: m.Refuse(); return;
        }
        CurveChanged(curve);
    }

    static constexpr std::uint32_t LightTrailsOffset = 116u;

    template <class Machine>
    FV_SCRIPT_CALL void CallRace(Machine &m, HostFunction function) {
        if (function >= F::FuncKeysRealNew &&
            function <= F::FuncKeysRealAssign) {
            Curve(m, function);
            return;
        }
        const std::uint32_t object = m.Argument(0u);
        if (object == 0u) {
            m.Raise();
        } else if (function <= F::ClipPlayerIsPlaying) {
            Clips(m, function, object);
        } else if (function <= F::BlockGetBlockSettings) {
            Blocks(m, function, object);
        } else if (function <= F::ChallengeGetTriggerGroup) {
            Challenge(m, function, object);
        } else if (function <= F::VehicleCarGetVehicleMaterial) {
            Car(m, function, object);
        } else if (function <= F::AnyPlayerGetLocalPlayer) {
            Player(m, function, object);
        } else {
            Rest(m, function, object);
        }
    }

    template <class Machine>
    FV_SCRIPT_HD static geometry::Vector LoadVector(Machine &m,
                                                    std::uint32_t at) {
        return {m.LoadReal(at), m.LoadReal(at + 4u), m.LoadReal(at + 8u)};
    }
    template <class Machine>
    FV_SCRIPT_HD static void StoreVector(Machine &m, std::uint32_t at,
                                         const geometry::Vector &value) {
        m.StoreReal(at, value.x);
        m.StoreReal(at + 4u, value.y);
        m.StoreReal(at + 8u, value.z);
    }
    template <class Machine>
    FV_SCRIPT_HD static geometry::Quaternion LoadQuaternion(Machine &m,
                                                            std::uint32_t at) {
        return {m.LoadReal(at), m.LoadReal(at + 4u), m.LoadReal(at + 8u),
                m.LoadReal(at + 12u)};
    }

    // A text by value goes to the place the script names.
    template <class Machine>
    FV_SCRIPT_HD static void ReturnText(Machine &m, std::uint32_t text) {
        m.CopyText(m.Argument(1u), text);
    }

    // ---- MediaTracker -----------------------------------------------------

    // The player of a block's picture, 0 for none. All pictures of a clip exist
    // from its start until it is stopped; at the times when a block does not
    // show, its picture is only hidden.
    template <class Machine>
    FV_SCRIPT_HD std::uint32_t PlayerOf(Machine &m, std::uint32_t block) {
        const std::uint32_t clip = m.Load(block + clip_block_record::Clip);
        for (std::uint32_t player = 0u; player < 2u; ++player) {
            const std::uint32_t at =
                    facts_.hostMemory + host_memory::InGameClipPlayer +
                    player * clip_player::Bytes;
            if (m.Load(at + clip_player::Playing) != 0u &&
                m.Load(at + clip_player::Clip) == clip) {
                return at;
            }
        }
        return 0u;
    }

    template <class Machine>
    FV_SCRIPT_HD void PictureText(Machine &m, HostFunction function,
                                  std::uint32_t block, std::uint32_t player) {
        const std::uint32_t state = m.Load(block + clip_block_record::State);
        const std::uint32_t start = m.Load(player + clip_player::Playing);
        if (function == F::ClipBlockTextGetText) {
            const bool given =
                    m.Load(state + clip_block_state::TextStart) == start;
            ReturnText(m, given ? state + clip_block_state::Text
                                : block + clip_block_record::Text);
        } else if (state != 0u) {
            m.AssignText(state + clip_block_state::Text, m.Argument(1u));
            m.Store(state + clip_block_state::TextStart, 4u, start);
        }
    }

    // Where a picture is changes nothing in the race. A script that asks
    // before it has put it anywhere gets the middle.
    template <class Machine>
    FV_SCRIPT_HD static void PicturePlace(Machine &m, bool reads,
                                          std::uint32_t block) {
        const std::uint32_t state = m.Load(block + clip_block_record::State);
        const std::uint32_t place = state + clip_block_state::Place;
        const std::uint32_t given = m.Argument(1u);
        if (!reads) {
            if (state == 0u) return;  // no script ever asks
            m.Copy(place, given, 48u);
            m.Store(state + clip_block_state::Placed, 4u, 1u);
        } else if (m.Load(state + clip_block_state::Placed) != 0u) {
            m.Copy(given, place, 48u);
        } else {
            StoreVector(m, given, {1.0f, 0.0f, 0.0f});
            StoreVector(m, given + 12u, {0.0f, 1.0f, 0.0f});
            StoreVector(m, given + 24u, {0.0f, 0.0f, 1.0f});
            StoreVector(m, given + 36u, {0.0f, 0.0f, 0.0f});
        }
    }

    // Every frame the game gives the vertices what the keys have at the clip's
    // time; what a script changes holds until then.
    template <class Machine>
    FV_SCRIPT_HD void Vertex(Machine &m, HostFunction function,
                             std::uint32_t block, std::uint32_t player) {
        const std::uint32_t state = m.Load(block + clip_block_record::State);
        const std::uint32_t count =
                m.Load(block + clip_block_record::VertexCount);
        const bool reads = function <= F::ClipBlockTrianglesGetVertexColor;
        const std::uint32_t vertex = m.Argument(reads ? 2u : 1u);
        if (vertex >= count) {
            m.Raise();
            return;
        }
        const std::uint32_t kind =
                static_cast<std::uint32_t>(function) -
                static_cast<std::uint32_t>(
                        reads ? F::ClipBlockTrianglesGetVertexCoord
                              : F::ClipBlockTrianglesSetVertexCoord);
        if (state == 0u ||
            (m.Load(block + clip_block_record::Reads) >> kind & 1u) == 0u) {
            return;  // no script ever asks
        }
        const std::uint32_t bytes = kind == 2u ? 16u : 12u;
        const std::uint32_t frame =
                m.Load(facts_.hostMemory + host_memory::Frames);
        const std::uint32_t list =
                state + clip_block_state::Changed + 4u * kind;
        std::uint32_t changed = m.Load(list);
        if (!reads && changed == 0u) {
            const std::uint32_t whole = count * (4u + bytes);
            changed = m.Allocate(whole);
            for (std::uint32_t at = 0u; at < whole && m.Runs(); at += 4u) {
                m.Store(changed + at, 4u, 0u);
            }
            m.Store(list, 4u, changed);
        }
        if (!m.Runs()) return;
        const std::uint32_t own = changed + vertex * (4u + bytes);
        if (!reads) {
            m.Store(own, 4u, frame);
            m.Copy(own + 4u, m.Argument(2u), bytes);
            return;
        }
        const std::uint32_t to = m.Argument(1u);
        if (changed != 0u && m.Load(own) == frame) {
            m.Copy(to, own + 4u, bytes);
        } else if (kind == 2u) {
            m.Copy(to, m.Load(block + clip_block_record::Colors) + 16u * vertex,
                   bytes);
        } else if (kind == 1u) {
            StoreVector(m, to, {0.0f, 0.0f, -1.0f});
        } else {
            StoreVector(m, to, VertexPlace(m, block, player, vertex, count));
        }
    }

    template <class Machine>
    FV_SCRIPT_HD static geometry::Vector VertexPlace(Machine &m,
                                                     std::uint32_t block,
                                                     std::uint32_t player,
                                                     std::uint32_t vertex,
                                                     std::uint32_t count) {
        const std::uint32_t keys = m.Load(block + clip_block_record::KeyCount);
        const std::uint32_t times = m.Load(block + clip_block_record::KeyTimes);
        const float time = m.LoadReal(player + clip_player::Time);
        std::uint32_t next = 0u;
        while (next < keys && m.LoadReal(times + 4u * next) <= time) ++next;
        const std::uint32_t before = next == 0u ? 0u : next - 1u;
        if (next == keys) --next;
        const std::uint32_t vertices =
                m.Load(block + clip_block_record::Vertices) + 12u * vertex;
        const geometry::Vector from =
                LoadVector(m, vertices + 12u * count * before);
        const geometry::Vector goal =
                LoadVector(m, vertices + 12u * count * next);
        const float start = m.LoadReal(times + 4u * before);
        const float length = m.LoadReal(times + 4u * next) - start;
        const float share =
                before == next || std::fabs(length) < 1.0e-5f
                        ? 0.0f
                        : (time - start) / length;
        return {(goal.x - from.x) * share + from.x,
                (goal.y - from.y) * share + from.y,
                (goal.z - from.z) * share + from.z};
    }

    template <class Machine>
    FV_SCRIPT_CALL void Clips(Machine &m, HostFunction function,
                              std::uint32_t object) {
        // Pictures and curves of functions are nothing the race knows.
        if (function < F::ClipBlockGetStartTime) {
            m.Refuse();
            return;
        }
        if (function >= F::ClipPlayerStop) {
            ClipPlayer(m, function, object);
            return;
        }
        const std::uint32_t type = m.Load(object + clip_block_record::Type);
        switch (function) {
        case F::ClipBlockGetStartTime:
            m.Return(m.Load(object + clip_block_record::Start));
            return;
        case F::ClipBlockGetEndTime:
            m.Return(m.Load(object + clip_block_record::End));
            return;
        case F::ClipBlockIsVisible:
            m.Return(PlayerOf(m, object) != 0u ? 1u : 0u);
            return;
        case F::ClipBlockGetType: m.Return(type); return;
        default: break;
        }
        const std::uint32_t player = PlayerOf(m, object);
        if (player == 0u) {
            m.Raise();
            return;
        }
        std::uint32_t wanted = type;
        if (function >= F::ClipBlockTrianglesGetVertexCount) {
            wanted = ClipBlockTriangles;
        } else if (function >= F::ClipBlockTransitionFadeGetColor) {
            wanted = ClipBlockFade;
        } else if (function >= F::ClipBlockTextGetText) {
            wanted = ClipBlockText;
        } else if (function == F::ClipBlockImageSetImage) {
            wanted = ClipBlockImage;
        }
        if (type != wanted) {
            m.Raise();
            return;
        }
        switch (function) {
        // Only seen.
        case F::ClipBlockReset:
        case F::ClipBlockImageSetImage:
        case F::ClipBlockTransitionFadeSetColor: break;
        case F::ClipBlockGetLocation:
        case F::ClipBlockSetLocation:
            PicturePlace(m, function == F::ClipBlockGetLocation, object);
            break;
        case F::ClipBlockTextGetText:
        case F::ClipBlockTextSetText:
            PictureText(m, function, object, player);
            break;
        case F::ClipBlockTrianglesGetVertexCount:
            m.Return(m.Load(object + clip_block_record::VertexCount));
            break;
        default:
            if (wanted == ClipBlockTriangles) {
                Vertex(m, function, object, player);
            } else {
                m.Refuse();
            }
            break;
        }
    }

    template <class Machine>
    FV_SCRIPT_HD void ClipPlayer(Machine &m, HostFunction function,
                                 std::uint32_t player) {
        switch (function) {
        case F::ClipPlayerStop:
            m.Store(player + clip_player::Playing, 4u, 0u);
            break;
        case F::ClipPlayerPlay: {
            const std::uint32_t clip = m.Argument(1u);
            if (clip == 0u) {
                m.Raise();
                break;
            }
            PlayClip(player, clip);
            break;
        }
        case F::ClipPlayerSetPlaySpeed:
            m.Store(player + clip_player::Speed, 4u, m.Argument(1u));
            break;
        default:
            m.Return(m.Load(player + clip_player::Playing) != 0u ? 1u : 0u);
            break;
        }
    }

    // ---- Blocks -----------------------------------------------------------

    template <class Machine>
    FV_SCRIPT_CALL void Blocks(Machine &m, HostFunction function,
                               std::uint32_t object) {
        if (function == F::BlockGroupGetName) {
            ReturnText(m, object + named_record::Name);
            return;
        }
        const std::uint32_t applied = m.Load(object + block_record::Applied);
        const auto is = [&](std::uint32_t bit) {
            m.Return((applied & bit) != 0u ? 1u : 0u);
        };
        const auto vector = [&](std::uint32_t bit, std::uint32_t offset) {
            if ((applied & bit) == 0u) {
                m.Raise();
            } else {
                StoreVector(m, m.Argument(1u), LoadVector(m, object + offset));
            }
        };
        const auto state = [&] {
            return m.Load(object + block_record::State);
        };
        switch (function) {
        case F::BlockSettingsIsOffsetApplied: is(BlockHasOffset); break;
        case F::BlockSettingsIsRotationApplied: is(BlockHasRotation); break;
        case F::BlockSettingsIsScaleApplied: is(BlockHasScale); break;
        case F::BlockSettingsIsMotionApplied: is(BlockMoves); break;
        case F::BlockSettingsIsOriginOffsetApplied: is(BlockHasOrigin); break;
        case F::BlockSettingsGetOffset:
            vector(BlockHasOffset, block_record::Offset);
            break;
        case F::BlockSettingsGetRotation:
            vector(BlockHasRotation, block_record::Rotation);
            break;
        case F::BlockSettingsGetScale:
            vector(BlockHasScale, block_record::Scale);
            break;
        case F::BlockSettingsGetOriginOffset:
            vector(BlockHasOrigin, block_record::OriginOffset);
            break;
        case F::BlockSettingsIsInBlockGroup: {
            const std::uint32_t count = m.Load(object + block_record::Groups);
            const std::uint32_t list =
                    m.Load(object + block_record::Groups + 4u);
            std::uint32_t found = 0u;
            for (std::uint32_t index = 0u; index < count && m.Runs();
                 ++index) {
                if (m.Load(list + index * 4u) == m.Argument(1u)) found = 1u;
            }
            m.Return(found);
            break;
        }
        case F::BlockSettingsIsDynamic: is(BlockIsDynamic); break;
        case F::BlockSettingsIsInvisible: is(BlockIsInvisible); break;
        case F::BlockSettingsIsNonCollidable: is(BlockHasNoCollision); break;
        case F::BlockSettingsGetSpawnPointAlterMethod:
            m.Return(m.Load(object + block_record::SpawnMethod));
            break;
        case F::BlockSettingsGetBlockTriggerActivationMethod:
            m.Return(m.Load(object + block_record::TriggerMethod));
            break;
        case F::BlockSettingsGetRespawnCapability:
            m.Return(m.Load(object + block_record::RespawnMethod));
            break;
        case F::BlockSettingsGetManualSpawnPointLocation:
        case F::BlockSettingsGetManualSpawnPointRotation:
            if (m.Load(object + block_record::SpawnMethod) != 1u) {
                m.Raise();
                break;
            }
            StoreVector(m, m.Argument(1u),
                        LoadVector(m, object + SpawnPart(function)));
            break;

        case F::BlockStateIsVisible: {
            const bool changed =
                    state() != 0u &&
                    (m.Load(state()) & block_state::VisibilityBit) != 0u;
            m.Return(((applied & BlockIsInvisible) != 0u) == changed ? 1u
                                                                     : 0u);
            break;
        }
        case F::BlockStateIsCollidable: {
            const bool changed =
                    state() != 0u &&
                    (m.Load(state()) & block_state::CollisionBit) != 0u;
            m.Return(((applied & BlockHasNoCollision) != 0u) == changed ? 1u
                                                                        : 0u);
            break;
        }
        case F::BlockStateGetPosition:
        case F::BlockStateGetRotation:
            Location(m, object, function == F::BlockStateGetRotation);
            break;
        case F::BlockStateCanChangeLocation: is(BlockMovesByScript); break;
        case F::BlockStateCanChangeFlags: is(BlockIsDynamic); break;
        case F::BlockStateSetPosition:
        case F::BlockStateSetRotation:
            Move(m, object, function == F::BlockStateSetRotation);
            break;
        case F::BlockStateSetFlags:
            if ((applied & BlockIsDynamic) == 0u) {
                m.Raise();
            } else {
                static_cast<void>(SetFlag(
                        m, state(), block_state::VisibilityBit,
                        (applied & BlockIsInvisible) != 0u, m.Argument(1u)));
                if (SetFlag(m, state(), block_state::CollisionBit,
                            (applied & BlockHasNoCollision) != 0u,
                            m.Argument(2u))) {
                    race_.ChangeBlock(object);
                }
            }
            break;

        case F::BlockGetId:
        case F::BlockGetCollection:
        case F::BlockGetAuthor:
            ReturnText(m, object + block_record::Identifiers +
                                  (static_cast<std::uint32_t>(function) -
                                   static_cast<std::uint32_t>(F::BlockGetId)) *
                                          8u);
            break;
        case F::BlockGetBlockState:
            m.ReturnObject((applied & BlockHasPicture) != 0u ? object : 0u);
            break;
        case F::BlockGetBlockSettings:
            m.ReturnObject((applied & BlockHasSettings) != 0u ? object : 0u);
            break;
        default: m.Refuse(); break;
        }
    }

    FV_SCRIPT_HD static std::uint32_t SpawnPart(HostFunction function) {
        return function == F::BlockSettingsGetManualSpawnPointLocation
                       ? block_record::SpawnPosition
                       : block_record::SpawnRotation;
    }

    // 0: off, 1: on, otherwise as it is. Whether that changed something.
    template <class Machine>
    FV_SCRIPT_HD static bool SetFlag(Machine &m, std::uint32_t state,
                                     std::uint32_t bit, bool before,
                                     std::uint32_t option) {
        if (option > 1u) return false;
        const std::uint32_t word = m.Load(state);
        const std::uint32_t changed =
                (option != 0u) != before ? word | bit : word & ~bit;
        m.Store(state, 4u, changed);
        return changed != word;
    }

    template <class Machine>
    FV_SCRIPT_HD static std::uint32_t LocationOf(Machine &m,
                                                 std::uint32_t block) {
        const std::uint32_t state = m.Load(block + block_record::State);
        return state != 0u && (m.Load(state) & block_state::MovedBit) != 0u
                       ? state + block_state::Location
                       : block + block_record::Location;
    }

    template <class Machine>
    FV_SCRIPT_HD static void Location(Machine &m, std::uint32_t block,
                                      bool rotation) {
        const std::uint32_t from = LocationOf(m, block);
        const std::uint32_t to = m.Argument(1u);
        if (!rotation) {
            StoreVector(m, to, LoadVector(m, from + 36u));
            return;
        }
        geometry::Matrix turn;
        for (std::uint32_t index = 0u; index < 9u; ++index) {
            turn.m[index] = m.LoadReal(from + index * 4u);
        }
        const geometry::Quaternion value = geometry::QuaternionOf(turn);
        m.StoreReal(to, value.w);
        m.StoreReal(to + 4u, value.x);
        m.StoreReal(to + 8u, value.y);
        m.StoreReal(to + 12u, value.z);
    }

    template <class Machine>
    FV_SCRIPT_HD void Move(Machine &m, std::uint32_t block, bool rotation) {
        const std::uint32_t state = m.Load(block + block_record::State);
        if ((m.Load(block + block_record::Applied) & BlockMovesByScript) ==
            0u) {
            m.Raise();
            return;
        }
        const std::uint32_t to = state + block_state::Location;
        if ((m.Load(state) & block_state::MovedBit) == 0u) {
            m.Copy(to, block + block_record::Location, 48u);
            m.Store(state, 4u, m.Load(state) | block_state::MovedBit);
        }
        if (!rotation) {
            StoreVector(m, to + 36u, LoadVector(m, m.Argument(1u)));
            race_.ChangeBlock(block);
            return;
        }
        const geometry::Matrix turn =
                geometry::MatrixOf(LoadQuaternion(m, m.Argument(1u)));
        for (std::uint32_t index = 0u; index < 9u; ++index) {
            m.StoreReal(to + index * 4u, turn.m[index]);
        }
        race_.ChangeBlock(block);
    }

    // ---- The map ----------------------------------------------------------

    template <class Machine>
    FV_SCRIPT_CALL void Challenge(Machine &m, HostFunction function,
                                  std::uint32_t object) {
        std::uint32_t list = challenge_record::BlockGroups;
        switch (function) {
        case F::ParameterSetGetName:
        case F::TriggerGroupGetName:
            ReturnText(m, object + named_record::Name);
            return;
        case F::ChallengeGetBlockGroup: break;
        case F::ChallengeGetParameterSet:
            list = challenge_record::ParameterSets;
            break;
        case F::ChallengeGetTriggerGroup:
            list = challenge_record::TriggerGroups;
            break;
        default:
            ReturnText(m, object + challenge_record::Identifiers +
                                  (static_cast<std::uint32_t>(function) -
                                   static_cast<std::uint32_t>(
                                           F::ChallengeGetChallengeId)) *
                                          8u);
            return;
        }
        const std::uint32_t count = m.Load(object + list);
        const std::uint32_t names = m.Load(object + list + 4u);
        std::uint32_t found = 0u;
        for (std::uint32_t index = 0u; index < count && found == 0u && m.Runs();
             ++index) {
            const std::uint32_t one = m.Load(names + index * 4u);
            if (m.SameText(one + named_record::Name, m.Argument(1u))) {
                found = one;
            }
        }
        m.ReturnObject(found);
    }

    // ---- The car ----------------------------------------------------------

    template <class Machine>
    FV_SCRIPT_CALL void Car(Machine &m, HostFunction function,
                            std::uint32_t object) {
        const bool model =
                HostObjectOf(object) == HostObject::ModelTunings;
        switch (function) {
        case F::TuningsGetTuningCount: m.Return(1u); break;
        case F::TuningsGetCurrentTuningIndex: m.Return(0u); break;
        case F::TuningsGetTuningFromIndex:
            if (m.Argument(1u) != 0u) {
                m.Raise();
            } else {
                m.ReturnObject(HostAddress(model ? HostObject::ModelTuning
                                                 : HostObject::Tuning));
            }
            break;
        case F::TuningsSetCurrentTuningIndex:
            if (m.Argument(1u) != 0u) m.Raise();
            break;
        case F::VehicleCarBlock:
        case F::VehicleCarUnblock:
            if (!race_.Block(function == F::VehicleCarBlock)) m.Refuse();
            break;
        case F::VehicleCarGetHmsDyna:
            m.ReturnObject(HostAddress(HostObject::Dyna));
            break;
        case F::VehicleCarGetCarTunings:
            m.ReturnObject(HostAddress(HostObject::Tunings));
            break;
        case F::VehicleCarGetCarTuningsModel:
            m.ReturnObject(HostAddress(HostObject::ModelTunings));
            break;
        case F::VehicleCarGetWheelCount: m.Return(race_.WheelCount()); break;
        case F::VehicleCarGetWheel:
            m.ReturnObject(m.Argument(1u) < race_.WheelCount()
                                   ? HostAddress(HostObject::Wheel,
                                                 m.Argument(1u))
                                   : 0u);
            break;
        case F::VehicleCarGetVehicleMaterialCount:
            m.Return(Constant(MaterialRecord()));
            break;
        case F::VehicleCarGetVehicleMaterial:
            if (m.Argument(1u) >= Constant(MaterialRecord())) {
                m.Raise();
            } else {
                m.ReturnObject(
                        HostAddress(HostObject::Material, m.Argument(1u)));
            }
            break;
        case F::VehicleMaterialGetMaterialId:
            m.Return(Constant(MaterialRecord() + 4u +
                              (HostOffsetOf(object) >> HostIndexShift) * 4u));
            break;
        // The tuning's name.
        default: Numbers(m, TuningFunctionOf(function), object); break;
        }
    }

    // Functions that read or set numbers of the car's tuning.
    template <class Machine>
    FV_SCRIPT_HD void Numbers(Machine &m, const TuningFunction &numbers,
                              std::uint32_t tuning) {
        const std::uint32_t from = m.Argument(1u);
        for (std::uint32_t index = 0u; index < numbers.count; ++index) {
            const std::uint32_t offset = numbers.offset + index * 4u;
            if (numbers.offset == TuningFunction::None ||
                TuningNumber(offset) == facts_.tuningCount) {
                m.Refuse();
            } else if (numbers.sets) {
                // Whichever tuning is asked, the mod sets the car's own.
                m.Store(HostAddress(HostObject::Tuning, 0u, offset), 4u,
                        numbers.count == 1u ? from
                                            : m.Load(from + index * 4u));
            } else if (numbers.count == 1u) {
                m.Return(m.Load(tuning + offset));
            } else {
                m.Store(from + index * 4u, 4u, m.Load(tuning + offset));
            }
        }
        if (numbers.sets && numbers.ofBody && m.Runs()) {
            race_.UpdateBody(numbers.bodyAsOnGround);
        }
    }

    FV_SCRIPT_HD static ScriptEvent EventOf(ScriptWaypoint passed) {
        return passed == ScriptWaypoint::Finish ? ScriptEvent::Finish
               : passed == ScriptWaypoint::Lap  ? ScriptEvent::Lap
                                                : ScriptEvent::CheckPoint;
    }

    // The game tells the scripts of it before it goes on.
    template <class Machine>
    FV_SCRIPT_HD void RaiseWaypoint(Machine &m, ScriptWaypoint passed,
                                    std::uint32_t block) {
        if (passed <= ScriptWaypoint::Nothing ||
            program_.mainModule >= program_.moduleCount) {
            return;
        }
        const std::uint32_t function =
                program_.modules[program_.mainModule]
                        .events[static_cast<std::uint32_t>(EventOf(passed))];
        if (function != ScriptModuleInfo::None) {
            m.RaiseEvent(function, facts_.race, block);
        }
    }

    // ---- The player -------------------------------------------------------

    template <class Machine>
    FV_SCRIPT_CALL void Player(Machine &m, HostFunction function,
                               std::uint32_t object) {
        const auto done = [&](bool simulated) {
            if (!simulated) m.Refuse();
        };
        switch (function) {
        case F::PlayerRespawn: done(race_.Respawn()); break;
        case F::PlayerTransform: {
            std::uint32_t car = 0u;
            while (car < facts_.carCount &&
                   !m.SameText(facts_.carNames + 8u * car, m.Argument(1u))) {
                ++car;
            }
            m.Return(car < facts_.carCount && RunSet(facts_.firstCarSet + car)
                             ? 1u
                             : 0u);
            break;
        }
        case F::PlayerGiveUp: done(race_.GiveUp()); break;
        case F::PlayerTriggerWaypointBlock: {
            const std::uint32_t block = m.Argument(1u);
            if (block == 0u ||
                m.Load(block + block_record::TriggerMethod) != 2u) {
                m.Raise();
                break;
            }
            const ScriptWaypoint passed = race_.TriggerWaypoint(
                    m.Load(block + block_record::Number));
            done(passed != ScriptWaypoint::NotSimulated);
            RaiseWaypoint(m, passed, block);
            break;
        }
        case F::PlayerScaleVehicle:
            done(race_.Scale(LoadVector(m, m.Argument(1u))));
            break;
        case F::PlayerSetSpawnLocRotation:
        case F::PlayerSetRespawnLocRotation:
            done(race_.SetSpawnRotation(
                    function == F::PlayerSetRespawnLocRotation,
                    geometry::MatrixOf(LoadQuaternion(m, m.Argument(1u)))));
            break;
        case F::PlayerSetSpawnLocPosition:
        case F::PlayerSetRespawnLocPosition:
            done(race_.SetSpawnPosition(
                    function == F::PlayerSetRespawnLocPosition,
                    LoadVector(m, m.Argument(1u))));
            break;
        case F::PlayerGetVehicleCar:
            m.ReturnObject(HostAddress(HostObject::Car));
            break;
        case F::PlayerGetVehicleScale:
            StoreVector(m, m.Argument(1u), race_.Size());
            break;
        // The box around the car's wheels and parts, as the mod adds it up
        // when it sets the car up (1005f28e, 1005edeb), is not known here.
        case F::PlayerGetVehicleBBoxCenter:
        case F::PlayerGetVehicleBBoxHalfDiag: m.Refuse(); break;
        case F::PlayerGetCurrentVehicleId:
            ReturnText(m, facts_.carNames + 8u * CarNumber());
            break;
        case F::AnyPlayerIsLocalPlayer: m.Return(1u); break;
        case F::AnyPlayerGetLocalPlayer: m.ReturnObject(object); break;
        case F::CheckPointTimeScoreCreate:
            m.Store(object, 4u, 0u);
            m.Store(object + 4u, 4u, 0u);
            break;
        // The name of the one who plays, and another car of the map.
        default: m.Refuse(); break;
        }
    }

    // ---- The race, its events, the console --------------------------------

    template <class Machine>
    FV_SCRIPT_CALL void Rest(Machine &m, HostFunction function,
                             std::uint32_t object) {
        const auto analog = [&](bool wanted) {
            const std::uint32_t type = m.Load(object + input_record::Type);
            if ((type >= 4u) == wanted) return true;
            m.Raise();
            return false;
        };
        switch (function) {
        // Written where nobody of the simulation reads it.
        case F::ConsoleInfo:
        case F::ConsoleWarn:
        case F::ConsoleError: break;

        case F::RaceGetPlayingPlayer:
        case F::PhysicalContactGetPlayer:
            m.ReturnObject(HostAddress(HostObject::Player));
            break;
        case F::RaceGetNetworkRace: m.ReturnObject(0u); break;
        case F::RaceIsNetworkRace: m.Return(0u); break;
        case F::RaceIsGameWindowFocused: m.Return(1u); break;
        case F::RaceIsGameWindowMinimized: m.Return(0u); break;
        case F::RaceGetIsCursorVisible:
            m.Return(m.Load(facts_.hostMemory + host_memory::CursorVisible));
            break;
        case F::RaceSetIsCursorVisible:
            m.Store(facts_.hostMemory + host_memory::CursorVisible, 4u,
                    m.Argument(1u) & 0xffu);
            break;
        case F::RaceSetCursorPos:
        case F::RaceSetCursorPosX:
        case F::RaceSetCursorPosY: break;
        // No recording tells where the mouse was. Most scripts that ask do
        // nothing with it.
        case F::RaceGetCursorPos:
            m.Store(m.Argument(1u), 4u, 0u);
            m.Store(m.Argument(1u) + 4u, 4u, 0u);
            break;
        case F::RaceExecuteParameterSet: {
            const std::uint32_t set = m.Argument(1u);
            if (set == 0u) {
                m.Raise();
            } else {
                RunSet(m.Load(set + named_record::Number));
            }
            break;
        }
        case F::RaceGetGravityForce:
            StoreVector(m, m.Argument(1u), race_.Gravity());
            break;
        case F::RaceSetGravityForce:
            race_.SetGravity(LoadVector(m, m.Argument(1u)));
            break;

        case F::BindInputEventGetBindName:
            ReturnText(m, m.Load(object + input_record::Name));
            break;
        case F::BindInputEventIsAnalogType: m.Return(0u); break;
        // The horn and the respawn, not the mod's own keys.
        case F::BindInputEventIsCancelable:
            m.Return(m.Load(object + input_record::Type) <
                                     input_record::FirstOfMod
                             ? 1u
                             : 0u);
            break;
        case F::BindInputEventGetEnabled:
            m.Return(m.Load(object + input_record::Enabled));
            break;
        case F::BindInputEventGetAnalog: m.Raise(); break;
        case F::VehicleInputEventGetInputType:
            m.Return(m.Load(object + input_record::Type));
            break;
        case F::VehicleInputEventIsAnalogType:
            m.Return(m.Load(object + input_record::Type) >= 4u ? 1u : 0u);
            break;
        case F::VehicleInputEventGetEnabled:
            if (analog(false)) {
                m.Return(m.Load(object + input_record::Enabled));
            }
            break;
        case F::VehicleInputEventGetAnalog:
            if (analog(true)) {
                m.Return(m.Load(object + input_record::Analog));
            }
            break;
        case F::VehicleInputEventSetEnabled:
            if (analog(false)) {
                m.Store(object + input_record::Enabled, 4u,
                        (m.Argument(1u) & 0xffu) != 0u ? 1u : 0u);
            }
            break;
        case F::VehicleInputEventSetAnalog:
            if (analog(true)) {
                m.Store(object + input_record::Analog, 4u, m.Argument(1u));
            }
            break;

        case F::PhysicalContactGetContactObjectType:
            m.Return(m.Load(object + contact_record::Block) != 0u ? 1u : 0u);
            break;
        case F::PhysicalContactGetVehicleContactPart:
            m.Return(m.Load(object + contact_record::Part));
            break;
        case F::PhysicalContactGetObjectContactTreeId:
        case F::PhysicalContactGetVehicleContactTreeId: {
            const bool car =
                    function == F::PhysicalContactGetVehicleContactTreeId;
            std::uint32_t length = 0u;
            while (race_.TreeName(car, length) != 0u) ++length;
            const std::uint32_t letters = m.NewText(m.Argument(1u), length);
            for (std::uint32_t index = 0u; index < length && m.Runs();
                 ++index) {
                m.Store(letters + index * 2u, 2u, race_.TreeName(car, index));
            }
            break;
        }
        case F::PhysicalContactGetBlock: {
            const std::uint32_t block =
                    m.Load(object + contact_record::Block);
            if (block == 0u) {
                m.Raise();
            } else if (block == contact_record::UnlistedBlock) {
                m.Refuse();
            } else {
                m.ReturnObject(block);
            }
            break;
        }
        // The camera's ray.
        default: m.Refuse(); break;
        }
    }

    const ScriptProgram &program_;
    const ScriptFacts &facts_;
    ScriptMemory memory_;
    Race &race_;
    bool unknown_ = false;
};

}  // namespace forevervalidator::scripts

#endif
