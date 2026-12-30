#ifndef TMNF_RACE_SCRIPT_FRAME_H
#define TMNF_RACE_SCRIPT_FRAME_H

#include <cstdint>

#include "engine/core/gm_types.h"
#include "engine/game/race_clip_steps.h"
#include "engine/scripts/script_facts.h"
#include "engine/scripts/script_host.h"
#include "engine/scripts/script_machine.h"
#include "engine/scripts/script_math.h"

// What a script sees of the player when an event starts.
struct RaceScriptPlayer {
    std::int32_t raceTimeMs = 0;
    std::uint32_t raceState = 0u;
    std::uint32_t respawnCount = 0u;
    std::uint32_t lap = 0u;
    std::uint32_t stuntsScore = 0u;
    float speedKmh = 0.0f;  // forwards
    std::uint32_t timeMs = 0u;       // of the whole race, with the countdown
    GmVec3 position{};               // of the car's body
};

// One of ReplayScriptInputs, as scripts see it.
struct RaceScriptInput {
    // VehicleInputEvent::InputType, or a key of facts.bindNames behind them.
    static constexpr std::uint32_t FirstAnalog = 4u;
    static constexpr std::uint32_t FirstBind = 6u;

    std::uint32_t kind = 0u;
    bool enabled = false;
    float analog = 0.0f;  // left is above 0, as in the game's own events
};

// A contact of the car, as its handler gets it. A script can change all but
// the last two.
struct RaceScriptContact {
    std::uint32_t material = 0u;
    GmVec3 normal{};
    GmVec3 point{};
    GmVec3 speed{};
    GmVec3 replacement{};
    std::uint32_t accepted = 0u;
    std::uint32_t otherMaterial = 0u;
    // The other's number in the map's list of blocks.
    static constexpr std::uint32_t NoBlock = 0xffffffffu;
    static constexpr std::uint32_t UnlistedBlock = 0xfffffffeu;
    std::uint32_t block = NoBlock;
    std::uint32_t part = 0u;  // of the car: 0 or a wheel + 1
};

// A race's scripts and triggers, the same code for every engine. `Race` is what
// ScriptHost asks for. The words are those of ScriptProgram::memoryWords and stackWords.
template <class Race>
class RaceScripts {
public:
    FV_SCRIPT_HD RaceScripts(
            const forevervalidator::scripts::ScriptProgram &program,
            const forevervalidator::scripts::ScriptFacts &facts,
            const RaceGroupScripts *groupScripts, const RaceClipTables &tables,
            std::uint32_t *memory, std::uint32_t *stack, Race &race)
        : program_(program), facts_(facts), groupScripts_(groupScripts),
          tables_(tables), memory_(memory, program.memoryWords,
                                   {tables.scriptDraws, tables.scriptDrawCount}),
          race_(race),
          host_(program, facts, memory_, race),
          machine_(program, memory_, stack, host_) {}

    // The machine works on the host in here, which a copy's would not. A
    // compiler may copy what a function returns if it can be copied at all.
    RaceScripts(const RaceScripts &) = delete;
    RaceScripts &operator=(const RaceScripts &) = delete;

    // Before the first event of a race, and when it starts again.
    FV_SCRIPT_HD bool Initialise(std::uint32_t timeMs) {
        namespace host = forevervalidator::scripts::host_memory;
        if (!Good(machine_.Initialise())) return false;
        Host(host::FrameTime) = timeMs;
        TakeFromPlace();
        const std::uint32_t clip = Constant(
                facts_.challenge +
                forevervalidator::scripts::challenge_record::GlobalClip);
        if (clip != 0u) {
            host_.PlayClip(facts_.hostMemory + host::GlobalClipPlayer, clip);
        }
        return true;
    }

    // The car is back at a checkpoint.
    FV_SCRIPT_HD void Respawned() {
        namespace host = forevervalidator::scripts::host_memory;
        Host(host::InGameClipPlayer +
             forevervalidator::scripts::clip_player::Playing) = 0u;
        Host(host::LastClip) = 0u;
        Host(host::StartedClips) = 0u;
        Host(host::StartedClips + 4u) = 0u;
        // The car enters the trigger groups at its new place again.
        if (tables_.boxCount != 0u) memory_.At(facts_.groupsInside)[0] = 0u;
        host_.ForgetMaterials();
        TakeFromPlace();
    }

    // After every step of the game, with what the car had before it moved.
    FV_SCRIPT_HD void Stepped(const GmMat3 &rotation, const GmVec3 &position) {
        namespace host = forevervalidator::scripts::host_memory;
        constexpr std::uint32_t Words = host::CarPlaceWords;
        // Line by line, as the game has it.
        const float place[Words] = {
                rotation.basisX.x, rotation.basisY.x, rotation.basisZ.x,
                rotation.basisX.y, rotation.basisY.y, rotation.basisZ.y,
                rotation.basisX.z, rotation.basisY.z, rotation.basisZ.z,
                position.x,        position.y,        position.z};
        // (all are read before the first is written: a graphics card waits for
        // them once then)
        std::uint32_t last[Words];
        for (std::uint32_t word = 0u; word < Words; ++word) {
            last[word] = Host(host::CarPlaces + 4u * (Words + word));
        }
        for (std::uint32_t word = 0u; word < Words; ++word) {
            Host(host::CarPlaces + 4u * word) = last[word];
            Host(host::CarPlaces + 4u * (Words + word)) =
                    forevervalidator::scripts::math::BitsOf(place[word]);
        }
    }

    // One of the events that the game itself calls, only in the module without
    // a name.
    FV_SCRIPT_HD bool Event(forevervalidator::scripts::ScriptEvent event,
                            const RaceScriptPlayer &player,
                            std::uint32_t second = 0u,
                            std::uint32_t arguments = 1u,
                            std::uint32_t third = 0u) {
        const std::uint32_t function = Handler(event);
        if (function ==
            forevervalidator::scripts::ScriptModuleInfo::None) {
            return true;
        }
        Show(player);
        const std::uint32_t words[3] = {facts_.race, second, third};
        return Good(machine_.Run(function, words, arguments));
    }

    // What the player did. The recording holds the inputs as a script left
    // them, so what it changes here has been done already. `handled`: the game
    // does nothing more with it, which matters for a respawn.
    FV_SCRIPT_HD bool Input(const RaceScriptInput &input,
                            const RaceScriptPlayer &player, bool *handled) {
        namespace record = forevervalidator::scripts::input_record;
        using forevervalidator::scripts::ScriptEvent;
        constexpr std::uint32_t At =
                forevervalidator::scripts::host_memory::Input;
        Host(At + record::Name) =
                input.kind < RaceScriptInput::FirstBind
                ? 0u
                : facts_.bindNames +
                          8u * (input.kind - RaceScriptInput::FirstBind);
        Host(At + record::Type) = input.kind;
        Host(At + record::Enabled) = input.enabled ? 1u : 0u;
        Host(At + record::Analog) =
                forevervalidator::scripts::math::BitsOf(input.analog);
        const ScriptEvent event = input.kind < RaceScriptInput::FirstBind
                                          ? ScriptEvent::VehicleInput
                                          : ScriptEvent::BindInput;
        const bool good =
                Event(event, player, facts_.hostMemory + At, 3u,
                      static_cast<std::uint32_t>(player.raceTimeMs));
        *handled = good &&
                   Handler(event) !=
                           forevervalidator::scripts::ScriptModuleInfo::None &&
                   machine_.Ended() && (Returned() & 0xffu) != 0u;
        return good;
    }

    // The car has passed a block.
    FV_SCRIPT_HD bool Waypoint(forevervalidator::scripts::ScriptEvent event,
                               std::uint32_t block,
                               const RaceScriptPlayer &player) {
        return Event(event, player, BlockRecord(block), 2u);
    }

    // Before the car's own handling of a contact, which `handled` takes the
    // place of.
    FV_SCRIPT_HD bool Contact(RaceScriptContact &contact,
                              const RaceScriptPlayer &player, bool *handled) {
        namespace record = forevervalidator::scripts::contact_record;
        using forevervalidator::scripts::math::BitsOf;
        using forevervalidator::scripts::math::FloatOf;
        constexpr std::uint32_t At =
                forevervalidator::scripts::host_memory::Contact;
        const struct {
            std::uint32_t at;
            GmVec3 *value;
        } vectors[] = {{At + record::Normal, &contact.normal},
                       {At + record::LocalDistance, &contact.point},
                       {At + record::LocalSpeed, &contact.speed},
                       {At + record::Replacement, &contact.replacement}};
        for (const auto &vector : vectors) {
            Host(vector.at) = BitsOf(vector.value->x);
            Host(vector.at + 4u) = BitsOf(vector.value->y);
            Host(vector.at + 8u) = BitsOf(vector.value->z);
        }
        Host(At + record::Material) = contact.material;
        Host(At + record::AppliesForces) = contact.accepted;
        Host(At + record::OtherMaterial) = contact.otherMaterial;
        Host(At + record::Block) =
                contact.block == RaceScriptContact::NoBlock ? 0u
                : contact.block == RaceScriptContact::UnlistedBlock
                        ? record::UnlistedBlock
                        : BlockRecord(contact.block);
        Host(At + record::Part) = contact.part;
        const bool good =
                Event(forevervalidator::scripts::ScriptEvent::VehicleCollision,
                      player, facts_.hostMemory + At, 2u);
        *handled = good && machine_.Ended() && (Returned() & 0xffu) != 0u;
        for (const auto &vector : vectors) {
            vector.value->x = FloatOf(Host(vector.at));
            vector.value->y = FloatOf(Host(vector.at + 4u));
            vector.value->z = FloatOf(Host(vector.at + 8u));
        }
        contact.material = Host(At + record::Material);
        contact.accepted = Host(At + record::AppliesForces) & 0xffu;
        contact.otherMaterial = Host(At + record::OtherMaterial);
        return good;
    }

    // A drawn frame before the race starts: only the clips run.
    FV_SCRIPT_HD void FrameBeforeStart(const RaceScriptPlayer &player) {
        TurnClips(player.timeMs);
        if (tables_.cellCount.x != 0) StartClip(player);
    }

    // A drawn frame: onTick, then the triggers, then the clips that the car
    // starts. The mod takes the car's place before either.
    FV_SCRIPT_HD bool Frame(const GmIso4 &car,
                            const RaceScriptPlayer &player) {
        TurnClips(player.timeMs);
        const GmVec3 point = race_clips::CarPoint(tables_, car, race_.Setup());
        if (!Event(forevervalidator::scripts::ScriptEvent::Tick, player)) {
            return false;
        }
        if (tables_.boxCount != 0u &&
            !Triggers(point, player)) {
            return false;
        }
        if (tables_.cellCount.x != 0) StartClip(player);
        return true;
    }

    FV_SCRIPT_HD std::uint32_t Returned() const {
        return machine_.Returned();
    }
    FV_SCRIPT_HD bool TookTooLong() const { return machine_.TookTooLong(); }
    FV_SCRIPT_HD bool NeedsStack() const { return machine_.NeedsStack(); }

private:
    // The function of the module without a name for an event.
    FV_SCRIPT_HD std::uint32_t Handler(
            forevervalidator::scripts::ScriptEvent event) const {
        return program_.mainModule < program_.moduleCount
                       ? program_.modules[program_.mainModule]
                                 .events[static_cast<std::uint32_t>(event)]
                       : forevervalidator::scripts::ScriptModuleInfo::None;
    }

    FV_SCRIPT_HD void TakeFromPlace() {
        namespace host = forevervalidator::scripts::host_memory;
        const std::uint32_t One =
                forevervalidator::scripts::math::BitsOf(1.0f);
        for (std::uint32_t word = 0u; word < 2u * host::CarPlaceWords;
             ++word) {
            const std::uint32_t number = word % host::CarPlaceWords;
            Host(host::CarPlaces + 4u * word) =
                    number == 0u || number == 4u || number == 8u ? One : 0u;
        }
    }

    using Result = forevervalidator::scripts::ScriptResult;

    FV_SCRIPT_HD bool Good(Result result) const {
        return result == Result::Finished ||
               (result == Result::Exception && !host_.MetUnknown());
    }

    FV_SCRIPT_HD std::uint32_t &Host(std::uint32_t offset) {
        return *memory_.At(facts_.hostMemory + offset);
    }

    FV_SCRIPT_HD std::uint32_t Constant(std::uint32_t address) const {
        return program_.constants
                [(address - forevervalidator::scripts::ConstantBase) / 4u];
    }

    // ---- MediaTracker ----------------------------------------------------

    FV_SCRIPT_HD void TurnClips(std::uint32_t timeMs) {
        namespace host = forevervalidator::scripts::host_memory;
        namespace record = forevervalidator::scripts::clip_player;
        using forevervalidator::scripts::math::BitsOf;
        using forevervalidator::scripts::math::FloatOf;
        const float passed =
                static_cast<float>(timeMs - Host(host::FrameTime)) * 0.001f;
        Host(host::FrameTime) = timeMs;
        ++Host(host::Frames);
        constexpr std::uint32_t players[] = {host::InGameClipPlayer,
                                             host::GlobalClipPlayer};
        for (const std::uint32_t player : players) {
            if (Host(player + record::Playing) == 0u) continue;
            const float moved = passed * FloatOf(Host(player + record::Speed));
            const float time = moved + FloatOf(Host(player + record::Time));
            Host(player + record::Time) = BitsOf(time);
            const float length = FloatOf(
                    Constant(Host(player + record::Clip) +
                             forevervalidator::scripts::clip_record::Length));
            if (length >= 0.0f && length <= time) {
                Host(player + record::Playing) = 0u;
            }
        }
    }

    FV_SCRIPT_HD std::uint64_t StartedClips() {
        namespace host = forevervalidator::scripts::host_memory;
        return Host(host::StartedClips) |
               static_cast<std::uint64_t>(Host(host::StartedClips + 4u))
                       << 32u;
    }

    // As race_clips::AdvanceClips, for a map whose clips change nothing by
    // themselves.
    FV_SCRIPT_HD void StartClip(const RaceScriptPlayer &player) {
        namespace host = forevervalidator::scripts::host_memory;
        const std::int32_t number =
                race_clips::ClipAt(tables_, player.position);
        const std::uint32_t counted = static_cast<std::uint32_t>(number + 1);
        if (counted == 0u || counted == Host(host::LastClip) ||
            !race_clips::ConditionHolds(
                    tables_.clips[number].condition, player.speedKmh,
                    player.raceTimeMs > 0
                            ? static_cast<std::uint32_t>(player.raceTimeMs)
                            : 0u,
                    StartedClips())) {
            return;
        }
        Host(host::LastClip) = counted;
        const std::uint32_t bit = tables_.clips[number].startedBit;
        if (bit != NoRaceClipBit) {
            Host(host::StartedClips + bit / 32u * 4u) |= 1u << bit % 32u;
        }
        // {how many, where their addresses are}.
        const std::uint32_t clips =
                Constant(facts_.challenge +
                         forevervalidator::scripts::challenge_record::
                                 InGameClips) +
                forevervalidator::scripts::clip_group_record::Clips;
        if (static_cast<std::uint32_t>(number) < Constant(clips)) {
            host_.PlayClip(
                    facts_.hostMemory + host::InGameClipPlayer,
                    Constant(Constant(clips + 4u) +
                             static_cast<std::uint32_t>(number) * 4u));
        }
    }

    FV_SCRIPT_HD std::uint32_t BlockRecord(std::uint32_t number) const {
        return facts_.blocks +
               number * forevervalidator::scripts::block_record::Bytes;
    }

    FV_SCRIPT_HD void Show(const RaceScriptPlayer &player) {
        namespace host = forevervalidator::scripts::host_memory;
        Host(host::RaceTime) = static_cast<std::uint32_t>(player.raceTimeMs);
        Host(host::RaceState) = player.raceState;
        Host(host::RespawnCount) = player.respawnCount;
        Host(host::Lap) = player.lap;
        Host(host::StuntsScore) = player.stuntsScore;
        const float speed = std::fabs(player.speedKmh);
        Host(host::DisplaySpeed) =
                speed < 1.0e9f ? static_cast<std::uint32_t>(speed) : 0u;
        Host(host::Setup) = race_.Setup();
    }

    // The block a box belongs to is given to the scripts; when the car leaves
    // a group there is none.
    FV_SCRIPT_HD bool Holds(std::uint32_t number, std::uint32_t block,
                            const RaceScriptPlayer &player, bool *holds) {
        const std::uint32_t script = groupScripts_[number].condition;
        if (script == RaceGroupScripts::None) {
            *holds = race_clips::ConditionHolds(
                    tables_.groups[number].condition, player.speedKmh,
                    player.raceTimeMs > 0
                            ? static_cast<std::uint32_t>(player.raceTimeMs)
                            : 0u,
                    StartedClips());
            return true;
        }
        if (!RunGroup(script, number, block, player, 3u)) return false;
        *holds = (machine_.Returned() & 0xffu) != 0u;
        return true;
    }

    FV_SCRIPT_HD bool RunGroup(std::uint32_t script, std::uint32_t number,
                               std::uint32_t block,
                               const RaceScriptPlayer &player,
                               std::uint32_t arguments) {
        Show(player);
        const std::uint32_t words[3] = {
                facts_.race,
                facts_.triggerGroups +
                        number * forevervalidator::scripts::named_record::Bytes,
                block};
        return Good(machine_.Run(script, words, arguments));
    }

    FV_SCRIPT_HD bool Act(std::uint32_t action, std::uint32_t script,
                          std::uint32_t number, std::uint32_t block,
                          const RaceScriptPlayer &player,
                          std::uint32_t arguments) {
        if (script != RaceGroupScripts::None) {
            return RunGroup(script, number, block, player, arguments);
        }
        if (action != RaceTriggerGroup::NoAction) host_.RunSet(action);
        return true;
    }

    FV_SCRIPT_HD bool Triggers(const GmVec3 &point,
                               const RaceScriptPlayer &player) {
        // {how many, then a number and a count for each}.
        std::uint32_t *inside = memory_.At(facts_.groupsInside);
        for (std::uint32_t index = 0u; index < inside[0]; ++index) {
            inside[2u + index * 2u] = 0u;
        }
        for (std::uint32_t box = 0u; box < tables_.boxCount; ++box) {
            const RaceTriggerBox &trigger = tables_.boxes[box];
            if (!race_clips::IsInside(trigger, point)) continue;
            const std::uint32_t block = BlockRecord(trigger.block);
            for (std::uint32_t index = 0u; index < trigger.groupCount;
                 ++index) {
                if (!Touch(tables_.boxGroups[trigger.firstGroup + index],
                           block, inside, player)) {
                    return false;
                }
            }
        }
        std::uint32_t place = 0u;
        while (place < inside[0]) {
            if (inside[2u + place * 2u] != 0u) {
                ++place;
                continue;
            }
            const std::uint32_t number = inside[1u + place * 2u];
            bool holds = false;
            if (!Holds(number, 0u, player, &holds) ||
                (holds && !Act(tables_.groups[number].leave,
                               groupScripts_[number].leave, number, 0u, player,
                               2u))) {
                return false;
            }
            --inside[0];
            for (std::uint32_t index = place; index < inside[0]; ++index) {
                inside[1u + index * 2u] = inside[3u + index * 2u];
                inside[2u + index * 2u] = inside[4u + index * 2u];
            }
        }
        return true;
    }

    // The car is in a box of a group.
    FV_SCRIPT_HD bool Touch(std::uint32_t number, std::uint32_t block,
                            std::uint32_t *inside,
                            const RaceScriptPlayer &player) {
        bool holds = false;
        if (!Holds(number, block, player, &holds)) return false;
        if (!holds) return true;
        std::uint32_t place = 0u;
        while (place < inside[0] && inside[1u + place * 2u] != number) ++place;
        const bool entered = place == inside[0];
        if (entered) {
            inside[1u + place * 2u] = number;
            inside[2u + place * 2u] = 0u;
            ++inside[0];
        }
        const RaceTriggerGroup &group = tables_.groups[number];
        const RaceGroupScripts &scripts = groupScripts_[number];
        if (!Act(entered ? group.enter : group.inside,
                 entered ? scripts.enter : scripts.inside, number, block,
                 player, 3u)) {
            return false;
        }
        ++inside[2u + place * 2u];
        return true;
    }

    const forevervalidator::scripts::ScriptProgram &program_;
    const forevervalidator::scripts::ScriptFacts &facts_;
    const RaceGroupScripts *groupScripts_;
    const RaceClipTables &tables_;
    forevervalidator::scripts::ScriptMemory memory_;
    Race &race_;
    forevervalidator::scripts::ScriptHost<Race> host_;
    forevervalidator::scripts::ScriptMachine<
            forevervalidator::scripts::ScriptHost<Race>>
            machine_;
};

#endif
