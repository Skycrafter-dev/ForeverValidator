#include "engine/game/race_script_plan.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <string>
#include <string_view>

#include "engine/scripts/script_digest_builder.h"
#include "engine/scripts/script_memory.h"
#include "engine/scripts/script_tuning.h"

namespace {

using namespace forevervalidator::scripts;

// Of 4 bytes, for a race on the processor.
constexpr std::uint32_t HeapWords = 1u << 18;
constexpr std::uint32_t StackWords = 1u << 16;

std::uint32_t Bits(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// UTF-8 as UTF-16; what is no UTF-8 is taken for Latin letters.
std::string Wide(const std::string &text) {
    std::string wide;
    const auto add = [&wide](std::uint32_t unit) {
        wide += static_cast<char>(unit & 0xffu);
        wide += static_cast<char>(unit >> 8u);
    };
    for (std::size_t at = 0u; at < text.size();) {
        const auto byte = [&](std::size_t index) {
            return static_cast<std::uint32_t>(
                    static_cast<std::uint8_t>(text[index]));
        };
        const std::uint32_t first = byte(at);
        const std::size_t length = first < 0xc0u   ? 1u
                                   : first < 0xe0u ? 2u
                                   : first < 0xf0u ? 3u
                                                   : 4u;
        std::uint32_t letter = length == 1u ? first
                                            : first & (0xffu >> (length + 1u));
        bool good = at + length <= text.size();
        for (std::size_t index = 1u; index < length && good; ++index) {
            good = (byte(at + index) & 0xc0u) == 0x80u;
            letter = letter << 6u | (byte(at + index) & 0x3fu);
        }
        if (!good) letter = first;
        at += good ? length : 1u;
        if (letter >= 0x10000u) {
            letter -= 0x10000u;
            add(0xd800u + (letter >> 10u & 0x3ffu));
            letter = 0xdc00u + (letter & 0x3ffu);
        }
        add(letter);
    }
    return wide;
}

// Writes records among a program's constants.
class FactWriter {
public:
    explicit FactWriter(ScriptImage &image) : image_(image) {}

    std::uint32_t Reserve(std::uint32_t bytes) {
        const auto address = static_cast<std::uint32_t>(
                ConstantBase + image_.constants.size() * 4u);
        image_.constants.resize(image_.constants.size() + bytes / 4u, 0u);
        return address;
    }
    void Set(std::uint32_t address, std::uint32_t word) {
        image_.constants[(address - ConstantBase) / 4u] = word;
    }
    std::uint32_t Get(std::uint32_t address) const {
        return image_.constants[(address - ConstantBase) / 4u];
    }
    void Set(std::uint32_t address, const GmVec3 &vector) {
        Set(address, Bits(vector.x));
        Set(address + 4u, Bits(vector.y));
        Set(address + 8u, Bits(vector.z));
    }
    void SetText(std::uint32_t address, const std::string &text) {
        const std::uint32_t added = AddScriptText(image_, Wide(text));
        Set(address, Get(added));
        Set(address + 4u, Get(added + 4u));
    }
    void SetList(std::uint32_t address,
                 const std::vector<std::uint32_t> &elements) {
        const std::uint32_t list =
                Reserve(static_cast<std::uint32_t>(elements.size()) * 4u);
        for (std::size_t index = 0u; index < elements.size(); ++index) {
            Set(list + static_cast<std::uint32_t>(index) * 4u,
                elements[index]);
        }
        Set(address, static_cast<std::uint32_t>(elements.size()));
        Set(address + 4u, elements.empty() ? 0u : list);
    }

private:
    ScriptImage &image_;
};

std::vector<std::uint32_t> Addresses(std::uint32_t first, std::size_t count,
                                     std::uint32_t bytes) {
    std::vector<std::uint32_t> addresses(count);
    for (std::size_t index = 0u; index < count; ++index) {
        addresses[index] = first + static_cast<std::uint32_t>(index) * bytes;
    }
    return addresses;
}

template <class Named, class NameOf>
std::uint32_t WriteNames(FactWriter &out, const std::vector<Named> &list,
                         NameOf name) {
    const std::uint32_t first = out.Reserve(
            static_cast<std::uint32_t>(list.size()) * named_record::Bytes);
    for (std::size_t index = 0u; index < list.size(); ++index) {
        const std::uint32_t record =
                first + static_cast<std::uint32_t>(index) * named_record::Bytes;
        out.SetText(record + named_record::Name, name(list[index]));
        out.Set(record + named_record::Number,
                static_cast<std::uint32_t>(index));
    }
    return first;
}

// A clip is over with the last block of its tracks, unless a track goes on.
float LengthOf(const TMUnlimiterMediaClip &clip) {
    float length = 0.0f;
    for (const TMUnlimiterMediaTrack &track : clip.tracks) {
        if (track.keepsPlaying) return -1.0f;
        if (!track.blocks.empty() && track.blocks.back().end > length) {
            length = track.blocks.back().end;
        }
    }
    return length;
}

// Writes the clips. A block gets race memory for what scripts may ask about
// its picture.
class ClipWriter {
public:
    ClipWriter(FactWriter &out, const TMUnlimiterMapScripts &scripts,
               std::uint32_t &words)
        : out_(out), words_(words) {
        const auto uses = [&](HostFunction function) {
            return scripts.Call(function);
        };
        readsPlaces_ = uses(HostFunction::ClipBlockGetLocation);
        readsTexts_ = uses(HostFunction::ClipBlockTextGetText);
        readsVertices_ =
                (uses(HostFunction::ClipBlockTrianglesGetVertexCoord) ? 1u
                                                                      : 0u) |
                (uses(HostFunction::ClipBlockTrianglesGetVertexNormal) ? 2u
                                                                       : 0u) |
                (uses(HostFunction::ClipBlockTrianglesGetVertexColor) ? 4u
                                                                      : 0u);
    }

    std::uint32_t WriteClip(const TMUnlimiterMediaClip &clip);
    std::uint32_t WriteClips(const std::vector<TMUnlimiterMediaClip> &clips);

private:
    void WriteState(std::uint32_t at, const TMUnlimiterMediaBlock &block);

    FactWriter &out_;
    std::uint32_t &words_;
    bool readsPlaces_ = false;
    bool readsTexts_ = false;
    std::uint32_t readsVertices_ = 0u;
};

void ClipWriter::WriteState(std::uint32_t at,
                            const TMUnlimiterMediaBlock &block) {
    const bool triangles =
            readsVertices_ != 0u && block.type == ClipBlockTriangles;
    if (!readsPlaces_ && !(readsTexts_ && block.type == ClipBlockText) &&
        !triangles) {
        return;
    }
    out_.Set(at + clip_block_record::State,
             ScriptMemory::Address(ScriptMemory::HeaderWords + words_));
    words_ += clip_block_state::Bytes / 4u;
    if (!triangles) return;
    const auto write = [&](std::uint32_t field, std::size_t count,
                           const auto &word) {
        const std::uint32_t list =
                out_.Reserve(static_cast<std::uint32_t>(count) * 4u);
        for (std::size_t index = 0u; index < count; ++index) {
            out_.Set(list + static_cast<std::uint32_t>(index) * 4u,
                     Bits(word(index)));
        }
        out_.Set(at + field, list);
    };
    out_.Set(at + clip_block_record::Reads, readsVertices_);
    out_.Set(at + clip_block_record::KeyCount,
             static_cast<std::uint32_t>(block.keyTimes.size()));
    write(clip_block_record::KeyTimes, block.keyTimes.size(),
          [&](std::size_t index) { return block.keyTimes[index]; });
    write(clip_block_record::Vertices, block.vertices.size() * 3u,
          [&](std::size_t index) {
              const GmVec3 &vertex = block.vertices[index / 3u];
              return index % 3u == 0u   ? vertex.x
                     : index % 3u == 1u ? vertex.y
                                        : vertex.z;
          });
    write(clip_block_record::Colors, block.colors.size(),
          [&](std::size_t index) { return block.colors[index]; });
}

std::uint32_t ClipWriter::WriteClip(const TMUnlimiterMediaClip &clip) {
    FactWriter &out = out_;
    const std::uint32_t record = out.Reserve(clip_record::Bytes);
    out.SetText(record + clip_record::Name, clip.name);
    out.Set(record + clip_record::Length, Bits(LengthOf(clip)));
    std::vector<std::uint32_t> tracks;
    for (const TMUnlimiterMediaTrack &track : clip.tracks) {
        tracks.push_back(out.Reserve(track_record::Bytes));
        out.SetText(tracks.back() + track_record::Name, track.name);
        std::vector<std::uint32_t> blocks;
        for (const TMUnlimiterMediaBlock &block : track.blocks) {
            const std::uint32_t at = out.Reserve(clip_block_record::Bytes);
            out.Set(at + clip_block_record::Type, block.type);
            out.Set(at + clip_block_record::Start, Bits(block.start));
            out.Set(at + clip_block_record::End, Bits(block.end));
            out.SetText(at + clip_block_record::Text, block.text);
            out.Set(at + clip_block_record::VertexCount, block.vertexCount);
            out.Set(at + clip_block_record::Clip, record);
            WriteState(at, block);
            blocks.push_back(at);
        }
        out.SetList(tracks.back() + track_record::Blocks, blocks);
    }
    out.SetList(record + clip_record::Tracks, tracks);
    return record;
}

std::uint32_t ClipWriter::WriteClips(
        const std::vector<TMUnlimiterMediaClip> &clips) {
    const std::uint32_t record = out_.Reserve(clip_group_record::Bytes);
    std::vector<std::uint32_t> list;
    for (const TMUnlimiterMediaClip &clip : clips) {
        list.push_back(WriteClip(clip));
    }
    out_.SetList(record + clip_group_record::Clips, list);
    return record;
}

void WriteBlock(FactWriter &out, const TMUnlimiterScriptBlock &block,
                std::uint32_t record, std::uint32_t number,
                std::uint32_t groups) {
    for (std::uint32_t axis = 0u; axis < 3u; ++axis) {
        out.Set(record + block_record::Coordinate + axis * 4u,
                block.coordinate[axis]);
    }
    out.Set(record + block_record::Direction, block.direction);
    out.Set(record + block_record::BlockType, block.blockType);
    out.Set(record + block_record::WaypointType, block.waypointType);
    out.SetText(record + block_record::Identifiers, block.name);
    out.SetText(record + block_record::Identifiers + 8u, block.collection);
    out.SetText(record + block_record::Identifiers + 16u, block.author);

    const TMUnlimiterBlockChange &change = block.change;
    std::uint32_t applied = 0u;
    const auto mark = [&](bool holds, std::uint32_t bit) {
        if (holds) applied |= bit;
    };
    mark(block.hasOffset, BlockHasOffset);
    mark(block.hasRotation, BlockHasRotation);
    mark(block.hasScale, BlockHasScale);
    const bool byScript = change.motion != nullptr && change.motion->byScript;
    // A block with a scale of its own stays where it is.
    mark(change.motion != nullptr &&
                 (block.trigger || (block.dynamic && !change.HasScale())) &&
                 (byScript || !change.motion->keys.empty()),
         BlockMoves);
    mark(block.dynamic && byScript, BlockMovesByScript);
    mark(block.hasOrigin, BlockHasOrigin);
    mark(block.dynamic, BlockIsDynamic);
    mark(change.invisible, BlockIsInvisible);
    mark(change.noCollision, BlockHasNoCollision);
    mark(!block.trigger, BlockHasPicture);
    mark(applied != BlockHasPicture || !block.groups.empty() ||
                 block.spawnMethod != 0u || block.triggerMethod != 0u ||
                 block.respawnMethod != 0u,
         BlockHasSettings);
    out.Set(record + block_record::Applied, applied);
    out.Set(record + block_record::Offset, change.offset);
    out.Set(record + block_record::Rotation, change.rotation);
    out.Set(record + block_record::Scale, change.scale);
    out.Set(record + block_record::OriginOffset, change.origin);
    std::vector<std::uint32_t> list;
    for (const std::uint32_t group : block.groups) {
        list.push_back(groups + group * named_record::Bytes);
    }
    out.SetList(record + block_record::Groups, list);
    out.Set(record + block_record::SpawnMethod, block.spawnMethod);
    out.Set(record + block_record::TriggerMethod, block.triggerMethod);
    out.Set(record + block_record::RespawnMethod, block.respawnMethod);
    out.Set(record + block_record::Number, number);
}

// The offsets of the tuning's numbers among what the scripts use, and from
// `firstCurve` on those of its curves.
std::vector<std::uint32_t> TuningOffsets(const TMUnlimiterMapScripts &scripts,
                                         std::uint32_t &firstCurve) {
    struct Property {
        const char *type;
        const char *name;
        std::uint32_t offset;
    };
    static constexpr Property Properties[] = {
#define FV_SCRIPT_PROPERTY(type, name, offset) {type, name, offset},
            FOREVERVALIDATOR_SCRIPT_PROPERTIES(FV_SCRIPT_PROPERTY)
#undef FV_SCRIPT_PROPERTY
    };
    // The host refuses those that are not simulated.
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> curves;
    const auto use = [&offsets](std::uint32_t offset) {
        if (std::find(offsets.begin(), offsets.end(), offset) ==
            offsets.end()) {
            offsets.push_back(offset);
        }
    };
    for (const HostFunction function : scripts.functions) {
        const TuningFunction numbers = TuningFunctionOf(function);
        std::uint32_t word = 0u;
        if (numbers.offset == TuningFunction::None ||
            !ReadTuningWord({}, numbers.offset, &word)) {
            continue;
        }
        for (std::uint32_t index = 0u; index < numbers.count; ++index) {
            use(numbers.offset + index * 4u);
        }
    }
    for (const Property &property : Properties) {
        const std::string type = property.type;
        if (type != "VehicleCarTuning") continue;
        const std::string name = type + "." + property.name;
        std::uint32_t word = 0u;
        if (std::find(scripts.properties.begin(), scripts.properties.end(),
                      name) == scripts.properties.end()) {
            continue;
        }
        if (ReadTuningWord({}, property.offset, &word)) use(property.offset);
        ReplayVehicleTuningDefinition any;
        if (TuningCurve(property.offset, any) != nullptr) {
            curves.push_back(property.offset);
        }
    }
    firstCurve = static_cast<std::uint32_t>(offsets.size());
    offsets.insert(offsets.end(), curves.begin(), curves.end());
    return offsets;
}

// The address of a curve among the constants, 0 for none.
std::uint32_t WriteCurve(FactWriter &out, std::uint32_t curveClass,
                         const std::optional<ReplayTuningCurveDefinition> &from) {
    if (!from) return 0u;
    const std::uint32_t object = out.Reserve(curve_object::Bytes);
    const std::uint32_t pairs = out.Reserve(12u);
    const auto count = static_cast<std::uint32_t>(from->keys.size());
    const std::uint32_t values = out.Reserve(count * 8u);
    out.Set(object, curveClass + 1u);
    out.Set(object + curve_object::Pairs, pairs);
    out.Set(object + curve_object::Interpolation,
            from->interpolation == ReplayTuningCurveInterpolation::Constant
                    ? 1u
                    : 0u);
    out.Set(pairs, count);
    out.Set(pairs + 4u, values);
    out.Set(pairs + 8u, count);
    for (std::uint32_t index = 0u; index < count; ++index) {
        out.Set(values + index * 8u, Bits(from->keys[index].position));
        out.Set(values + index * 8u + 4u, Bits(from->keys[index].value));
    }
    return object;
}

std::uint32_t WriteMaterials(FactWriter &out,
                             const VehicleMaterialSetDefinition &set) {
    const auto count = static_cast<std::uint32_t>(set.materials.size());
    const std::uint32_t record =
            out.Reserve((1u + count + count * vehicle_material::Words) * 4u);
    out.Set(record, count);
    for (std::uint32_t index = 0u; index < count; ++index) {
        const VehicleMaterialDefinition &material = set.materials[index];
        out.Set(record + (1u + index) * 4u, material.naturalId);
        const float words[vehicle_material::Words] = {
                material.blendableValues.x,
                material.blendableValues.y,
                material.blendableValues.z,
                material.blendableValues.w,
                material.fakeContactSpeedScale,
                material.fakeContactDepthMax,
                material.feedbackSpeedDivisor,
                material.feedbackScale};
        for (std::uint32_t word = 0u; word < vehicle_material::Words; ++word) {
            out.Set(record + (1u + count + index * vehicle_material::Words +
                              word) * 4u,
                    Bits(words[word]));
        }
    }
    return record;
}

// Whether what a set gives a curve or number does not depend on what the car
// had there.
bool SetGives(std::size_t set, std::uint32_t offset,
              const std::function<RaceCarSideEffects(
                      std::size_t set, RaceCarSetup &car)> &runSet) {
    RaceCarSetup cars[2];
    if (TuningCurve(offset, cars[0].tuning) != nullptr) {
        std::optional<ReplayTuningCurveDefinition> *curves[2];
        for (std::uint32_t index = 0u; index < 2u; ++index) {
            curves[index] = TuningCurve(offset, cars[index].tuning);
            curves[index]->emplace().keys.resize(1u + index);
            runSet(set, cars[index]);
        }
        return curves[0]->has_value() == curves[1]->has_value() &&
               (!*curves[0] ||
                (*curves[0])->keys.size() == (*curves[1])->keys.size());
    }
    std::uint32_t words[2] = {0u, 1u};
    for (std::uint32_t index = 0u; index < 2u; ++index) {
        WriteTuningWord(offset, words[index], cars[index].tuning);
        runSet(set, cars[index]);
        ReadTuningWord(cars[index].tuning, offset, &words[index]);
    }
    return words[0] == words[1];
}

}  // namespace

bool RaceScriptPlan::Handles(
        forevervalidator::scripts::ScriptEvent event) const {
    return image.mainModule < image.modules.size() &&
           image.modules[image.mainModule]
                           .events[static_cast<std::size_t>(event)] !=
                   forevervalidator::scripts::ScriptModuleInfo::None;
}

bool RaceScriptsChangeBlock(const RaceScriptPlan &plan,
                            std::uint32_t placement) {
    using namespace forevervalidator::scripts;
    if (placement >= plan.numberOfPlacement.size()) return false;
    const std::uint32_t number = plan.numberOfPlacement[placement];
    if (number >= plan.facts.blockCount) return false;
    const std::size_t state =
            (plan.facts.blocks - ConstantBase + number * block_record::Bytes +
             block_record::State) /
            4u;
    return plan.image.constants[state] != 0u;
}

namespace {

std::uint32_t FrameReadsOf(const TMUnlimiterMapScripts &scripts) {
    using forevervalidator::scripts::ReadsFrameContact;
    using forevervalidator::scripts::ReadsFrameEngine;
    using forevervalidator::scripts::ReadsFrameInputs;
    using forevervalidator::scripts::ReadsFrameSpeeds;
    using forevervalidator::scripts::ReadsWholeFrame;
    struct Read {
        std::string_view property;
        std::uint32_t reads;
    };
    static constexpr Read Reads[] = {
            {"VehicleCarState.speedForward", ReadsFrameSpeeds},
            {"VehicleCarState.speedSideward", ReadsFrameSpeeds},
            {"VehicleCarState.worldSpeed", ReadsFrameSpeeds},
            {"VehicleCarState.inputSteer", ReadsFrameInputs},
            {"VehicleCarState.inputGas", ReadsFrameInputs},
            {"VehicleCarState.inputBrake", ReadsFrameInputs},
            {"VehicleCarState.isTurbo", ReadsFrameEngine},
            {"VehicleCarState.burnoutActive", ReadsFrameEngine},
            {"VehicleCarState.rpm", ReadsFrameEngine},
            {"VehicleCarState.gearboxState", ReadsFrameEngine},
            {"VehicleCarState.hasAnyContact", ReadsFrameContact},
            // (the scripts' own memory has it: host_memory::CarPlaces)
            {"VehicleCarState.worldLocation", 0u}};
    std::uint32_t reads = 0u;
    for (const std::string &property : scripts.properties) {
        if (property.compare(0u, 16u, "VehicleCarState.") != 0 &&
            property.compare(0u, 6u, "State.") != 0) {
            continue;
        }
        const auto known = std::find_if(
                std::begin(Reads), std::end(Reads),
                [&](const Read &read) { return read.property == property; });
        reads |= known != std::end(Reads) ? known->reads
                                         : ReadsWholeFrame;
    }
    return reads;
}

// Whether scripts use a property of the car other than these. The search keeps
// these as they are; of the rest it works out what it needs itself.
bool LooksClosely(const TMUnlimiterMapScripts &scripts,
                  std::uint32_t frameReads) {
    if ((frameReads & forevervalidator::scripts::ReadsWholeFrame) != 0u) {
        return true;
    }
    static constexpr std::string_view Kept[] = {
            "HmsDyna.currentState",
            "HmsStateDyna.rotation", "HmsStateDyna.location",
            "HmsStateDyna.linearSpeed", "HmsStateDyna.addLinearSpeed",
            "HmsStateDyna.angularSpeed",
            "SimulationWheel.realTimeState",
            "RealTimeState.damperAbsorbVal", "RealTimeState.hasGroundContact",
            "RealTimeState.contactMaterialId", "RealTimeState.isSliding",
            "VehicleCar.maxLinearSpeed", "VehicleCar.isFreeWheeling",
            "VehicleCar.syncVehicleState", "VehicleCar.prevSyncVehicleState",
            "VehicleCar.hasAnyContact", "VehicleCar.hasAnyBodyContact",
            "VehicleCar.hasAnyLateralContact"};
    // (VehicleCarState: FrameReadsOf.)
    static constexpr std::string_view Car[] = {
            "HmsDyna.", "HmsStateDyna.", "SimulationWheel.", "RealTimeState.",
            "State.", "VehicleCar.", "Engine."};
    for (const std::string &property : scripts.properties) {
        const bool ofCar = std::any_of(
                std::begin(Car), std::end(Car), [&](std::string_view type) {
                    return property.compare(0u, type.size(), type) == 0;
                });
        if (ofCar && std::find(std::begin(Kept), std::end(Kept), property) ==
                             std::end(Kept)) {
            return true;
        }
    }
    return false;
}

}  // namespace

std::shared_ptr<const RaceScriptPlan> BuildRaceScriptPlan(
        const TMUnlimiterClips &clips, const std::vector<RaceCarSetup> &setups,
        const std::vector<std::string> &carNames,
        const std::vector<std::vector<TMUnlimiterParameterChange>> &switches,
        const std::vector<const VehicleMaterialSetDefinition *> &materials,
        const std::function<RaceCarSideEffects(std::size_t set,
                                               RaceCarSetup &car)> &runSet) {
    auto result = std::make_shared<RaceScriptPlan>();
    RaceScriptPlan &plan = *result;
    const TMUnlimiterMapScripts none;
    const TMUnlimiterMapScripts &scripts =
            clips.scripts != nullptr ? *clips.scripts : none;
    plan.image = scripts.image;
    plan.frameReads = FrameReadsOf(scripts);
    plan.looksClosely = LooksClosely(scripts, plan.frameReads);
    FactWriter out(plan.image);
    ScriptFacts &facts = plan.facts;

    const std::vector<std::uint32_t> offsets =
            TuningOffsets(scripts, facts.firstCurve);
    if (offsets.size() > host_memory::MaximumTunings) return nullptr;
    facts.tuningCount = static_cast<std::uint32_t>(offsets.size());
    facts.curveClass = scripts.curveClass;
    facts.tuningOffsets = out.Reserve(facts.tuningCount * 4u);
    facts.tuningValues = out.Reserve(
            facts.tuningCount * static_cast<std::uint32_t>(setups.size()) * 4u);
    for (std::uint32_t index = 0u; index < facts.tuningCount; ++index) {
        out.Set(facts.tuningOffsets + index * 4u, offsets[index]);
        for (std::size_t setup = 0u; setup < setups.size(); ++setup) {
            std::uint32_t word = 0u;
            if (index >= facts.firstCurve) {
                ReplayVehicleTuningDefinition tuning = setups[setup].tuning;
                word = WriteCurve(out, facts.curveClass,
                                  *TuningCurve(offsets[index], tuning));
            } else if (!ReadTuningWord(setups[setup].tuning, offsets[index],
                                       &word)) {
                return nullptr;
            }
            out.Set(facts.tuningValues +
                            (static_cast<std::uint32_t>(setup) *
                                     facts.tuningCount +
                             index) * 4u,
                    word);
        }
    }

    // The race's memory: the scripts' variables, then the host's.
    const std::uint32_t ownWords = plan.image.globalWords;
    std::uint32_t words = ownWords;
    const auto reserveMemory = [&words](std::uint32_t count) {
        const std::uint32_t address =
                ScriptMemory::Address(ScriptMemory::HeaderWords + words);
        words += count;
        return address;
    };
    facts.hostMemory = reserveMemory(host_memory::Bytes / 4u);
    facts.tunings = reserveMemory(facts.tuningCount);
    facts.curves = reserveMemory((facts.tuningCount - facts.firstCurve) *
                                 (car_curve::Bytes / 4u));
    if (scripts.Call(HostFunction::VehicleCarGetVehicleMaterialCount) ||
        scripts.Call(HostFunction::VehicleCarGetVehicleMaterial)) {
        std::size_t most = 0u;
        std::vector<std::uint32_t> records;
        for (const VehicleMaterialSetDefinition *set : materials) {
            records.push_back(WriteMaterials(out, *set));
            most = std::max(most, set->materials.size());
        }
        facts.materials = reserveMemory(static_cast<std::uint32_t>(most) *
                                        vehicle_material::Words);
        facts.materialsOfCars =
                out.Reserve(static_cast<std::uint32_t>(records.size()) * 4u);
        for (std::uint32_t car = 0u; car < records.size(); ++car) {
            out.Set(facts.materialsOfCars + car * 4u, records[car]);
        }
    }
    facts.carOfSetups =
            out.Reserve(static_cast<std::uint32_t>(setups.size()) * 4u);
    for (std::uint32_t setup = 0u; setup < setups.size(); ++setup) {
        out.Set(facts.carOfSetups + setup * 4u, setups[setup].car);
    }
    facts.triggerGroupCount =
            static_cast<std::uint32_t>(clips.triggerGroups.size());
    facts.groupsInside = reserveMemory(1u + 2u * facts.triggerGroupCount);

    const auto textItself = [](const std::string &name) { return name; };
    const auto nameOf = [](const auto &named) { return named.name; };
    const std::uint32_t groups =
            WriteNames(out, scripts.blockGroups, textItself);
    const std::uint32_t sets = WriteNames(out, clips.parameterSets, nameOf);
    facts.triggerGroups = WriteNames(out, clips.triggerGroups, nameOf);

    facts.blockCount = static_cast<std::uint32_t>(scripts.blocks.size());
    facts.blocks = out.Reserve(facts.blockCount * block_record::Bytes);
    std::vector<std::uint32_t> blocks;
    const bool canSwitch =
            scripts.Call(HostFunction::BlockStateSetFlags) ||
            std::any_of(switches.begin(), switches.end(),
                        [](const auto &of) { return !of.empty(); });
    for (std::uint32_t index = 0u; index < facts.blockCount; ++index) {
        const TMUnlimiterScriptBlock &block = scripts.blocks[index];
        const std::uint32_t record =
                facts.blocks + index * block_record::Bytes;
        plan.placementOfNumber.push_back(block.placement);
        if (block.placement != TMUnlimiterScriptBlock::NoPlacement) {
            plan.numberOfPlacement.push_back(index);
        }
        WriteBlock(out, block, record, index, groups);
        for (std::uint32_t word = 0u; word < 12u; ++word) {
            out.Set(record + block_record::Location + word * 4u,
                    Bits(block.location[word]));
        }
        if (block.dynamic) {
            plan.switchesStaticBlocks =
                    plan.switchesStaticBlocks ||
                    (canSwitch && (block.change.motion == nullptr ||
                                   block.change.HasScale()));
            out.Set(record + block_record::State,
                    reserveMemory(block_state::Bytes / 4u));
        }
        blocks.push_back(record);
    }

    facts.challenge = out.Reserve(challenge_record::Bytes);
    const std::uint32_t challenge = facts.challenge;
    out.SetList(challenge + challenge_record::Blocks, blocks);
    for (std::uint32_t axis = 0u; axis < 3u; ++axis) {
        out.Set(challenge + challenge_record::Size + axis * 4u,
                scripts.size[axis]);
    }
    out.SetText(challenge + challenge_record::Name, scripts.mapName);
    ClipWriter clipWriter(out, scripts, words);
    if (!scripts.introClip.empty()) {
        out.Set(challenge + challenge_record::IntroClip,
                clipWriter.WriteClip(scripts.introClip.front()));
    }
    if (!scripts.globalClip.empty()) {
        out.Set(challenge + challenge_record::GlobalClip,
                clipWriter.WriteClip(scripts.globalClip.front()));
    }
    out.Set(challenge + challenge_record::InGameClips,
            clipWriter.WriteClips(scripts.clips));
    out.Set(challenge + challenge_record::EndRaceClips,
            clipWriter.WriteClips(scripts.endClips));
    for (std::uint32_t index = 0u; index < std::size(scripts.identifiers);
         ++index) {
        out.SetText(challenge + challenge_record::Identifiers + index * 8u,
                    scripts.identifiers[index]);
    }
    out.SetList(challenge + challenge_record::BlockGroups,
                Addresses(groups, scripts.blockGroups.size(),
                          named_record::Bytes));
    out.SetList(challenge + challenge_record::ParameterSets,
                Addresses(sets, clips.parameterSets.size(),
                          named_record::Bytes));
    out.SetList(challenge + challenge_record::TriggerGroups,
                Addresses(facts.triggerGroups, clips.triggerGroups.size(),
                          named_record::Bytes));

    // In the order of ReplayScriptInputKind.
    const char *const binds[] = {"Horn", "Respawn",
                                 "TMUnlimiter - Action Key 1",
                                 "TMUnlimiter - Action Key 2"};
    facts.bindNames =
            out.Reserve(8u * static_cast<std::uint32_t>(std::size(binds)));
    for (std::uint32_t index = 0u; index < std::size(binds); ++index) {
        out.SetText(facts.bindNames + 8u * index, binds[index]);
    }

    const auto setCount =
            static_cast<std::uint32_t>(clips.parameterSets.size());
    facts.firstCarSet = setCount;
    facts.carCount = static_cast<std::uint32_t>(carNames.size());
    facts.carNames = out.Reserve(8u * facts.carCount);
    for (std::uint32_t index = 0u; index < facts.carCount; ++index) {
        out.SetText(facts.carNames + 8u * index, carNames[index]);
    }

    facts.race = out.Reserve(race_record::Bytes);
    out.Set(facts.race + race_record::Challenge, challenge);
    out.Set(facts.race + race_record::InGameClipPlayer,
            facts.hostMemory + host_memory::InGameClipPlayer);
    out.Set(facts.race + race_record::GlobalClipPlayer,
            facts.hostMemory + host_memory::GlobalClipPlayer);

    // Which of the scripts' numbers a set writes: those that come out the same
    // from two different cars.
    facts.tuningsOfSets = out.Reserve((setCount + facts.carCount) * 4u);
    for (std::size_t set = 0u; set < setCount + facts.carCount; ++set) {
        std::uint32_t mask = 0u;
        for (std::uint32_t index = 0u; index < facts.tuningCount; ++index) {
            if (SetGives(set, offsets[index], runSet)) mask |= 1u << index;
        }
        RaceCarSetup cars[2];
        cars[1].gravity = {1.0f, 1.0f, 1.0f};
        for (RaceCarSetup &car : cars) {
            if (runSet(set, car).resetsMaterials) {
                mask |= host_memory::ResetsMaterials;
            }
        }
        const GmVec3 &a = cars[0].gravity;
        const GmVec3 &b = cars[1].gravity;
        if (a.x == b.x) mask |= host_memory::SetsGravityX;
        if (a.y == b.y) mask |= host_memory::SetsGravityX << 1u;
        if (a.z == b.z) mask |= host_memory::SetsGravityX << 2u;
        out.Set(facts.tuningsOfSets + static_cast<std::uint32_t>(set) * 4u,
                mask);
    }

    facts.blocksOfSets = out.Reserve((setCount + facts.carCount) * 8u);
    for (std::uint32_t set = 0u; set < switches.size(); ++set) {
        std::vector<std::uint32_t> words;
        for (const TMUnlimiterParameterChange &change : switches[set]) {
            const auto what = BlockSwitchOf(change);
            const auto group = std::find(scripts.blockGroups.begin(),
                                         scripts.blockGroups.end(),
                                         change.text);
            const auto number = static_cast<std::uint32_t>(
                    group - scripts.blockGroups.begin());
            for (std::uint32_t index = 0u; index < facts.blockCount; ++index) {
                const TMUnlimiterScriptBlock &block = scripts.blocks[index];
                if (!block.dynamic ||
                    std::find(block.groups.begin(), block.groups.end(),
                              number) == block.groups.end()) {
                    continue;
                }
                words.insert(words.end(),
                             {blocks[index],
                              what->collision ? block_state::CollisionBit
                                              : block_state::VisibilityBit,
                              what->on ? 1u : 0u});
            }
        }
        const auto count = static_cast<std::uint32_t>(words.size());
        const std::uint32_t at = out.Reserve(count * 4u);
        for (std::uint32_t word = 0u; word < count; ++word) {
            out.Set(at + word * 4u, words[word]);
        }
        out.Set(facts.blocksOfSets + set * 8u, count / 3u);
        out.Set(facts.blocksOfSets + set * 8u + 4u, at);
    }

    for (const TMUnlimiterTriggerGroup &group : clips.triggerGroups) {
        plan.groups.push_back({group.conditionScript, group.enterScript,
                               group.insideScript, group.leaveScript});
    }
    plan.image.globalWords = words;
    plan.image.memoryWords = ScriptMemory::HeaderWords + words + HeapWords;
    plan.image.stackWords = StackWords;

    std::vector<std::uint32_t> events;
    if (plan.image.mainModule < plan.image.modules.size()) {
        const ScriptModuleInfo &module =
                plan.image.modules[plan.image.mainModule];
        events.assign(std::begin(module.events), std::end(module.events));
    }
    for (const RaceGroupScripts &group : plan.groups) {
        events.insert(events.end(), {group.condition, group.enter, group.inside,
                                     group.leave});
    }
    DigestScripts(plan.image, events, facts.race, ownWords);
    return result;
}
