#include "format/replay/tmunlimiter_map_reader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string_view>
#include <utility>

#include "engine/game/race_clip_script.h"
#include "format/scripts/script_linker.h"
#include "format/scripts/script_module.h"

namespace scripts = forevervalidator::scripts;

namespace {

constexpr std::uint32_t MaximumBlocks = 0x00020000u;
constexpr std::uint32_t MaximumEntries = 0x00010000u;
constexpr std::uint32_t BlockHasSkin = 0x8000u;
constexpr std::uint32_t Facade = 0xfacade01u;

// What each of 2.0's parameters is stored as, by its number: f a real, c a
// curve, l a list of reals, n a natural, b a flag, s a text, . nothing.
constexpr char ParameterKinds[] =
        "fffffffnncffcfffcfffcffffffff...........................ssfssssf"
        "ffffffffcncfffffffffcfffffffffffffnffffffffffffnfffffbfcffffffff"
        "ffcfcffffcfffnnnnfcfccfnffffffffffnfcffcfcffffffffcfflffffffflff"
        "lfcllfffflfffffffffncbffccfnffffffffffnffffnffcfnnfnffcfffccffcf"
        "fff............................................................."
        "................................................................"
        "................................................................"
        ".....f..fnss.......";
constexpr std::uint32_t ParameterCount = sizeof(ParameterKinds) - 1u;
constexpr std::uint8_t OperationMultiply = 2u;

using Effect = ETMUnlimiterEffect;

enum class EffectValue { None, Number, Blocks };

EffectValue ValueOf(Effect effect) {
    if (effect >= Effect::ShowBlocks &&
        effect <= Effect::BlocksWithCollision) {
        return EffectValue::Blocks;
    }
    const bool none = effect == Effect::InvertGravity ||
                      (effect >= Effect::ResetEverything &&
                       effect <= Effect::ResetGravityAxes) ||
                      effect == Effect::MoodTimeRuns ||
                      effect == Effect::MoodTimeStops ||
                      (effect >= Effect::MagnetsOn &&
                       effect <= Effect::MagnetsFollowSpeed);
    return none ? EffectValue::None : EffectValue::Number;
}

// How many effects of the car, resets and others a version knows. Its numbers
// run through the three lists in the order of the enumeration.
struct EffectLists {
    std::uint32_t car;
    std::uint32_t resets;
    std::uint32_t others;
};

EffectLists ListsOf(ETMUnlimiterVersion version) {
    switch (version) {
    case ETMUnlimiterVersion::V07: return {8u, 9u, 2u};
    case ETMUnlimiterVersion::V11: return {19u, 20u, 3u};
    case ETMUnlimiterVersion::V12: return {21u, 22u, 4u};
    default: return {29u, 25u, 15u};
    }
}

// Where version 1.3's list of multipliers starts.
constexpr std::uint32_t FirstMultiplier = 29u + 25u + 15u;

bool EffectByList(ETMUnlimiterVersion version, std::uint32_t list,
                  std::uint32_t index, Effect *out) {
    const EffectLists lists = ListsOf(version);
    const std::uint32_t counts[] = {lists.car, lists.resets, lists.others};
    constexpr Effect first[] = {Effect::SetAirGravity, Effect::ResetEverything,
                                Effect::StartClip};
    if (list >= 3u || index >= counts[list]) return false;
    *out = static_cast<Effect>(static_cast<std::uint32_t>(first[list]) + index);
    return true;
}

bool EffectByNumber(ETMUnlimiterVersion version, std::uint32_t number,
                    Effect *out) {
    // 1.3 repeats some in its list of multipliers.
    constexpr Effect multipliers[] = {
            Effect::ScaleGravity, Effect::ScaleMaximumSpeedForward,
            Effect::ScaleMaximumSpeedBackward, Effect::ScaleYellowBoost,
            Effect::ScaleRedBoost, Effect::ScaleAcceleration,
            Effect::ScaleYellowBoostDuration, Effect::ScaleRedBoostDuration,
            Effect::ScaleDriftDeceleration, Effect::ScaleAirDeceleration,
            Effect::ScaleSteering, Effect::ScaleSlopeAcceleration,
            Effect::ScaleBodyFriction, Effect::ScaleGrip, Effect::ScaleIdling,
            Effect::ScaleBraking, Effect::ScaleWaterBounce,
            Effect::ScaleAirStability};
    const EffectLists lists = ListsOf(version);
    std::uint32_t index = number;
    for (std::uint32_t list = 0u; list < 3u; ++list) {
        const std::uint32_t count = list == 0u   ? lists.car
                                    : list == 1u ? lists.resets
                                                 : lists.others;
        if (index < count) return EffectByList(version, list, index, out);
        index -= count;
    }
    if (version != ETMUnlimiterVersion::V13 ||
        index >= sizeof(multipliers) / sizeof(multipliers[0])) {
        return false;
    }
    *out = multipliers[index];
    return true;
}

std::uint32_t ContentOf(Effect effect) {
    return effect == Effect::AddScript || effect == Effect::RemoveScript
                   ? TMUnlimiterScripts
                   : TMUnlimiterTriggers;
}

class Cursor {
public:
    Cursor(const std::uint8_t *data, std::size_t offset, std::size_t end)
        : data_(data), offset_(offset), end_(end) {}

    // Reads give 0 after the first failure; Good() tells.
    bool Good() const { return good_; }
    void Fail() { good_ = false; }
    std::size_t Offset() const { return offset_; }
    std::size_t End() const { return end_; }
    bool AtEnd() const { return offset_ == end_; }
    void SetOffset(std::size_t offset) {
        if (offset < offset_ || offset > end_) {
            Fail();
        } else {
            offset_ = offset;
        }
    }

    std::uint8_t U8() { return static_cast<std::uint8_t>(Little(1u)); }
    std::uint16_t U16() { return static_cast<std::uint16_t>(Little(2u)); }
    std::uint32_t U32() { return Little(4u); }
    float Real() {
        const std::uint32_t bits = U32();
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    GmVec3 Real3() {
        const float x = Real();
        const float y = Real();
        const float z = Real();
        return {x, y, z};
    }
    void Skip(std::size_t count) {
        if (!good_ || count > end_ - offset_) {
            Fail();
        } else {
            offset_ += count;
        }
    }
    // An element takes at least `size` bytes, which bounds a damaged count.
    std::uint32_t Count(std::uint32_t maximum, std::size_t size) {
        const std::uint32_t count = U32();
        if (count > maximum || count > (end_ - offset_) / size) {
            Fail();
            return 0u;
        }
        return good_ ? count : 0u;
    }
    void SkipText() { Skip(U32()); }
    std::vector<std::uint8_t> Bytes() {
        const std::size_t length = U32();
        const std::size_t begin = offset_;
        Skip(length);
        return good_ ? std::vector<std::uint8_t>(data_ + begin,
                                                 data_ + begin + length)
                     : std::vector<std::uint8_t>{};
    }
    std::string Text() { return TextOf(U32()); }
    std::string ShortText() { return TextOf(U8()); }

private:
    std::string TextOf(std::size_t length) {
        const std::size_t begin = offset_;
        Skip(length);
        return good_ ? std::string(reinterpret_cast<const char *>(data_) +
                                           begin,
                                   length)
                     : std::string();
    }

    std::uint32_t Little(std::size_t count) {
        if (!good_ || count > end_ - offset_) {
            Fail();
            return 0u;
        }
        std::uint32_t value = 0u;
        for (std::size_t index = 0u; index < count; ++index) {
            value |= static_cast<std::uint32_t>(data_[offset_ + index])
                    << (8u * index);
        }
        offset_ += count;
        return value;
    }

    const std::uint8_t *data_;
    std::size_t offset_;
    std::size_t end_;
    bool good_ = true;
};

// 1.1 stores whole metres and steps of 5 degrees, 1.2 tenths of both.
float Tenths(std::uint32_t value) {
    return static_cast<float>(
            static_cast<double>(static_cast<std::int32_t>(value)) *
            static_cast<double>(0.1f));
}
float Whole(std::uint32_t value) {
    return static_cast<float>(static_cast<std::int32_t>(value));
}
GmVec3 Offset(Cursor &cursor, bool tenths) {
    const std::uint32_t x = cursor.U32();
    const std::uint32_t y = cursor.U32();
    const std::uint32_t z = cursor.U32();
    return tenths ? GmVec3{Tenths(x), Tenths(y), Tenths(z)}
                  : GmVec3{Whole(x), Whole(y), Whole(z)};
}
GmVec3 FiveDegreeSteps(Cursor &cursor) {
    const float x = static_cast<float>(cursor.U8()) * 5.0f;
    const float y = static_cast<float>(cursor.U8()) * 5.0f;
    const float z = static_cast<float>(cursor.U8()) * 5.0f;
    return {x, y, z};
}

bool Changed(const TMUnlimiterMapSettings &settings) {
    const GmVec3 &offset = settings.decorationOffset;
    const GmVec3 &scale = settings.decorationScale;
    return settings.decoration != ETMUnlimiterDecoration::Everything ||
           offset.x != 0.0f || offset.y != 0.0f || offset.z != 0.0f ||
           scale.x != 1.0f || scale.y != 1.0f || scale.z != 1.0f ||
           settings.noPylons || settings.emptyTrackBase;
}

void NoteContents(TMUnlimiterMapData &data) {
    bool changed = false;
    for (const TMUnlimiterMapBlock &block : data.blocks) {
        changed = changed || block.change.Any();
    }
    for (const TMUnlimiterMapData::Change &change : data.changes) {
        changed = changed || change.change.Any();
    }
    if (changed) {
        data.settings.contents |= TMUnlimiterChangedBlocks;
    }
    if (Changed(data.settings)) {
        data.settings.contents |= TMUnlimiterChangedDecoration;
    }
}

using EffectSet = std::vector<TMUnlimiterClipEffect>;

void AddClip(std::uint32_t clip, EffectSet effects, TMUnlimiterMapData &data) {
    for (const TMUnlimiterClipEffect &effect : effects) {
        data.settings.contents |= ContentOf(effect.effect);
    }
    if (!effects.empty()) {
        data.clips.clips.push_back({clip, std::move(effects), {}});
    }
}

void AddClipScript(std::uint32_t clip, std::vector<std::uint8_t> script,
                   TMUnlimiterMapData &data) {
    const ClipScriptSupport support = CheckClipScript(script);
    if (support != ClipScriptSupport::Simulated) {
        data.settings.contents |= TMUnlimiterScripts;
    }
    if (support == ClipScriptSupport::NotSimulated) return;
    data.settings.contents |= TMUnlimiterTriggers;
    TMUnlimiterClip entry;
    entry.clip = clip;
    entry.script = std::move(script);
    data.clips.clips.push_back(std::move(entry));
}

EffectSet ReadEffectSet(Cursor &cursor, ETMUnlimiterVersion version) {
    EffectSet set;
    cursor.SkipText();
    const std::uint32_t count = cursor.Count(MaximumEntries, 4u);
    for (std::uint32_t index = 0u; index < count && cursor.Good(); ++index) {
        TMUnlimiterClipEffect entry;
        if (!EffectByNumber(version, cursor.U32(), &entry.effect)) {
            cursor.Fail();
            break;
        }
        switch (ValueOf(entry.effect)) {
        case EffectValue::None: break;
        case EffectValue::Number: entry.value = cursor.Real(); break;
        case EffectValue::Blocks: entry.blocks = cursor.ShortText(); break;
        }
        set.push_back(std::move(entry));
    }
    return set;
}

// 1.3 has five lists of actions when it is running. Some of them do nothing,
// and numbers start at 1. `out` is empty for an action without effect on a race.
bool ReadRunningAction(std::uint32_t list, std::uint32_t number, bool *text,
                       bool *value, std::optional<Effect> *out) {
    constexpr std::uint32_t lengths[] = {31u, 26u, 13u, 13u, 19u};
    if (list >= 5u || number >= lengths[list]) return false;
    constexpr Effect world[] = {
            Effect::StartClip, Effect::StartAndShowClip, Effect::AddScript,
            Effect::RemoveScript, Effect::StartClip, Effect::StartClip,
            Effect::SetMoodTime, Effect::MoodTimeRuns, Effect::MoodTimeStops,
            Effect::SetMoodTimeSpeed, Effect::MagnetsOn, Effect::MagnetsOff};
    constexpr std::uint32_t enginePitch = 23u;
    out->reset();
    *text = *value = false;
    if (number == 0u) return true;
    Effect effect = Effect::ResetEverything;
    switch (list) {
    case 0u:
        *value = number != 3u;
        if (number == enginePitch) return true;
        if (!EffectByList(ETMUnlimiterVersion::V13, 0u,
                          number - (number > enginePitch ? 2u : 1u),
                          &effect)) {
            return false;
        }
        break;
    case 1u:
        if (!EffectByList(ETMUnlimiterVersion::V13, 1u, number - 1u,
                          &effect)) {
            return false;
        }
        break;
    case 2u:
        *value = number < 8u || number == 10u;
        if (number == 5u || number == 6u) return true;
        effect = world[number - 1u];
        break;
    case 3u:
        *value = number == 10u || number == 11u;
        *text = !*value;
        if (number > 4u) return true;
        effect = static_cast<Effect>(
                static_cast<std::uint32_t>(Effect::ShowBlocks) + number - 1u);
        break;
    default:
        *value = true;
        if (!EffectByNumber(ETMUnlimiterVersion::V13,
                            FirstMultiplier + number - 1u, &effect)) {
            return false;
        }
        break;
    }
    *out = effect;
    return true;
}

bool ReadRunningActions(const std::vector<std::uint8_t> &plain,
                        EffectSet *out) {
    Cursor cursor(plain.data(), 0u, plain.size());
    const std::uint32_t count = cursor.Count(MaximumEntries, 2u);
    for (std::uint32_t index = 0u; index < count && cursor.Good(); ++index) {
        const std::uint32_t list = cursor.U8();
        const std::uint32_t number = cursor.U8();
        TMUnlimiterClipEffect entry;
        std::optional<Effect> effect;
        bool text = false;
        bool value = false;
        if (!ReadRunningAction(list, number, &text, &value, &effect)) {
            return false;
        }
        if (value) entry.value = cursor.Real();
        if (text) entry.blocks = cursor.ShortText();
        if (effect) {
            entry.effect = *effect;
            out->push_back(std::move(entry));
        }
    }
    return cursor.Good() && cursor.AtEnd();
}

// Which clips of the map run an effect set (kind 0) or a script (1).
void ReadClipResources(Cursor &cursor, const std::vector<EffectSet> &sets,
                       const std::vector<std::vector<std::uint8_t>> &scripts,
                       TMUnlimiterMapData &data) {
    const std::uint32_t count = cursor.Count(MaximumEntries, 9u);
    for (std::uint32_t index = 0u; index < count && cursor.Good(); ++index) {
        const std::uint32_t clip = cursor.U32();
        const std::uint8_t kind = cursor.U8();
        const std::uint32_t resource = cursor.U32();
        if (kind != 0u && resource < scripts.size() &&
            data.settings.version == ETMUnlimiterVersion::V13) {
            AddClipScript(clip, scripts[resource], data);
        } else if (kind != 0u) {
            data.settings.contents |= TMUnlimiterScripts;
        } else if (resource < sets.size()) {
            AddClip(clip, sets[resource], data);
        } else {
            cursor.Fail();
        }
    }
}

void ReadGameBlock(Cursor &cursor, bool shortCoordinate,
                   const TMUnlimiterArchive &archive,
                   TMUnlimiterMapBlock &block) {
    const auto name = [&](std::string *out) {
        std::size_t offset = cursor.Offset();
        if (!cursor.Good() || !archive.readName(&offset, out)) {
            cursor.Fail();
            return;
        }
        cursor.SetOffset(offset);
    };
    name(&block.name);
    name(&block.collection);
    for (std::uint32_t &coordinate : block.coordinate) {
        coordinate = shortCoordinate ? cursor.U8() : cursor.U32();
    }
    block.direction = cursor.U8();
    block.flags = cursor.U32();
    if ((block.flags & BlockHasSkin) != 0u) {
        name(&block.skinAuthor);
        std::size_t offset = cursor.Offset();
        block.skin = offset;
        if (!cursor.Good() || !archive.skipNode(&offset)) {
            cursor.Fail();
            return;
        }
        cursor.SetOffset(offset);
    }
}

// The block changes of 0.7 to 1.3, as 2.0 stores them.
void ReadOldChange(Cursor &cursor, ETMUnlimiterVersion version,
                   TMUnlimiterBlockChange &change) {
    const bool v13 = version == ETMUnlimiterVersion::V13;
    const std::uint32_t flags = v13 ? cursor.U16() : cursor.U8();
    change.inverted = (flags & 1u) != 0u;
    if (version == ETMUnlimiterVersion::V07) {
        change.classicTerrain = (flags & 2u) != 0u;
        return;
    }
    if (v13) {
        if ((flags & 2u) != 0u) change.offset = cursor.Real3();
        if ((flags & 4u) != 0u) change.rotation = cursor.Real3();
        if ((flags & 8u) != 0u) change.scale = cursor.Real3();
        change.invisible = (flags & 0x20u) != 0u;
        change.noCollision = (flags & 0x40u) != 0u;
        if ((flags & 0x80u) != 0u) change.spawn = ETMUnlimiterSpawn::WithBlock;
        if ((flags & 0x100u) != 0u) cursor.U32();  // its group
        change.classicTerrain = (flags & 0x200u) != 0u;
        return;
    }
    const bool tenths = version == ETMUnlimiterVersion::V12;
    if ((flags & 2u) != 0u) change.offset = Offset(cursor, tenths);
    if ((flags & 4u) != 0u) {
        change.rotation = tenths ? Offset(cursor, true)
                                 : FiveDegreeSteps(cursor);
    }
    change.classicTerrain = (flags & 8u) != 0u;
}

// A block type of a file beside the game: its name and author, in place of the
// name and environment of the game's own.
void ReadCustomBlockPlace(Cursor &cursor, TMUnlimiterMapBlock &block) {
    block.custom = true;
    block.collection = TMUnlimiterCustomBlockCollection;
    for (std::uint32_t &coordinate : block.coordinate) {
        coordinate = cursor.U32();
    }
    block.direction = cursor.U8();
    block.flags = cursor.U32();
}

void ReadCustomBlock(Cursor &cursor, const TMUnlimiterArchive &archive,
                     TMUnlimiterMapBlock &block) {
    std::size_t offset = cursor.Offset();
    if (!cursor.Good() || !archive.readName(&offset, &block.name) ||
        !archive.readName(&offset, &block.author)) {
        cursor.Fail();
        return;
    }
    cursor.SetOffset(offset);
    ReadCustomBlockPlace(cursor, block);
}

// A block of a type that the map brings along itself.
void ReadEmbeddedBlock(Cursor &cursor, const TMUnlimiterMapData &data,
                       TMUnlimiterMapBlock &block) {
    const std::uint32_t type = cursor.U32();
    if (data.embeddedBlocks == nullptr ||
        type >= data.embeddedBlocks->types.size()) {
        cursor.Fail();
        return;
    }
    block.name = data.embeddedBlocks->types[type].name;
    block.author = data.embeddedBlocks->types[type].author;
    ReadCustomBlockPlace(cursor, block);
}

void ReadOldBlocks(Cursor &cursor, const TMUnlimiterArchive &archive,
                   TMUnlimiterMapData &data) {
    const ETMUnlimiterVersion version = data.settings.version;
    const bool hasType = version >= ETMUnlimiterVersion::V11;
    const bool hasChange = version >= ETMUnlimiterVersion::V07;
    const std::uint32_t count = cursor.Count(MaximumBlocks, 16u);
    data.blocks.reserve(count);
    for (std::uint32_t index = 0u; index < count && cursor.Good(); ++index) {
        TMUnlimiterMapBlock block;
        const std::uint8_t type = hasType ? cursor.U8() : 0u;
        if (type == 2u) {
            data.settings.contents |= TMUnlimiterCustomBlocks;
            ReadCustomBlock(cursor, archive, block);
            ReadOldChange(cursor, version, block.change);
            data.blocks.push_back(std::move(block));
            continue;
        }
        if (type != 0u) {
            cursor.Fail();
            return;
        }
        ReadGameBlock(cursor, version == ETMUnlimiterVersion::V04, archive,
                      block);
        if (hasChange) ReadOldChange(cursor, version, block.change);
        data.blocks.push_back(std::move(block));
    }
}

bool ReadOldVersions(Cursor &cursor, bool stadium,
                     const TMUnlimiterArchive &archive,
                     TMUnlimiterMapData &data) {
    TMUnlimiterMapSettings &settings = data.settings;
    const ETMUnlimiterVersion version = settings.version;
    data.replacesBlocks = true;
    settings.terrainStoredInPlace = true;
    std::vector<std::vector<std::uint8_t>> scripts;
    if (version == ETMUnlimiterVersion::V06 ||
        version == ETMUnlimiterVersion::V07) {
        if (stadium && (cursor.U8() & 1u) != 0u) {
            settings.decoration = ETMUnlimiterDecoration::SkyOnly;
        }
    } else if (version >= ETMUnlimiterVersion::V11) {
        const std::uint8_t flags = cursor.U8();
        if (version == ETMUnlimiterVersion::V13) {
            settings.decoration =
                    static_cast<ETMUnlimiterDecoration>((flags >> 2u) & 3u);
            settings.noPylons = (flags & 0x10u) != 0u;
            settings.emptyTrackBase = (flags & 0x20u) != 0u;
            if (settings.decoration != ETMUnlimiterDecoration::Nothing) {
                if ((flags & 1u) != 0u) {
                    settings.decorationOffset = cursor.Real3();
                }
                if ((flags & 2u) != 0u) {
                    settings.decorationScale = cursor.Real3();
                }
            }
        } else {
            if ((flags & 1u) != 0u) {
                settings.decorationOffset = Offset(cursor, false);
            }
            if ((flags & 2u) != 0u) {
                settings.decoration = ETMUnlimiterDecoration::SkyOnly;
            }
        }
        scripts.resize(cursor.Count(MaximumEntries, 8u));
        for (std::vector<std::uint8_t> &script : scripts) {
            cursor.SkipText();  // name
            script = cursor.Bytes();
        }
    }
    if (version >= ETMUnlimiterVersion::V07) {
        std::vector<EffectSet> sets(cursor.Count(MaximumEntries, 8u));
        for (EffectSet &set : sets) set = ReadEffectSet(cursor, version);
        ReadClipResources(cursor, sets, scripts, data);
        if (version == ETMUnlimiterVersion::V13) {
            const std::uint32_t groups = cursor.Count(MaximumEntries, 4u);
            for (std::uint32_t index = 0u; index < groups && cursor.Good();
                 ++index) {
                cursor.SkipText();
            }
        }
    }
    ReadOldBlocks(cursor, archive, data);
    return cursor.Good() && cursor.AtEnd();
}

std::vector<float> Reals(Cursor &cursor) {
    std::vector<float> values(cursor.Count(MaximumEntries, 4u));
    for (float &value : values) value = cursor.Real();
    return values;
}

// The chunks of the game's curve (CFuncKeysReal), without a node's head.
ReplayTuningCurveDefinition ReadCurve(Cursor &cursor,
                                      const TMUnlimiterArchive &archive) {
    constexpr std::uint32_t Positions = 0x05002001u;
    constexpr std::uint32_t Name = 0x05002003u;
    constexpr std::uint32_t Values = 0x0501a001u;
    ReplayTuningCurveDefinition curve;
    std::vector<float> positions;
    std::vector<float> values;
    for (std::uint32_t chunk = cursor.U32(); cursor.Good() && chunk != Facade;
         chunk = cursor.U32()) {
        if (chunk == Positions) {
            positions = Reals(cursor);
        } else if (chunk == Name) {
            std::string ignored;
            std::size_t offset = cursor.Offset();
            if (!archive.readName(&offset, &ignored)) cursor.Fail();
            cursor.SetOffset(offset);
        } else if (chunk == Values) {
            values = Reals(cursor);
            curve.interpolation = cursor.U32() == 1u
                    ? ReplayTuningCurveInterpolation::Constant
                    : ReplayTuningCurveInterpolation::Linear;
        } else {
            cursor.Fail();
        }
    }
    if (positions.empty() || positions.size() != values.size()) cursor.Fail();
    for (std::size_t index = 0u; index < positions.size() && cursor.Good();
         ++index) {
        curve.keys.push_back({positions[index], values[index]});
    }
    return curve;
}

TMUnlimiterParameterSet ReadParameterSet20(Cursor &cursor,
                                           const TMUnlimiterArchive &archive) {
    TMUnlimiterParameterSet set;
    set.name = cursor.Text();
    const std::uint32_t count = cursor.Count(MaximumEntries, 5u);
    for (std::uint32_t index = 0u; index < count && cursor.Good(); ++index) {
        TMUnlimiterParameterChange change;
        const std::uint32_t parameter = cursor.U32();
        const std::uint8_t operation = cursor.U8();
        if (parameter >= ParameterCount || operation > OperationMultiply) {
            cursor.Fail();
            break;
        }
        change.parameter = static_cast<std::uint16_t>(parameter);
        change.operation =
                static_cast<ETMUnlimiterParameterOperation>(operation);
        const char kind = ParameterKinds[parameter];
        if (kind == '.') {
            // Nothing stored.
        } else if (kind == 's') {
            change.text = cursor.Text();
        } else if (kind == 'b') {
            change.natural = cursor.U8();
        } else if (kind == 'f' || operation == OperationMultiply) {
            change.value = cursor.Real();
        } else if (kind == 'n') {
            change.natural = cursor.U32();
        } else if (kind == 'l') {
            change.list = Reals(cursor);
        } else {
            change.curve = ReadCurve(cursor, archive);
        }
        set.changes.push_back(std::move(change));
    }
    return set;
}

bool SwitchesBlocks(const std::vector<TMUnlimiterParameterSet> &sets) {
    return std::any_of(sets.begin(), sets.end(), [](const auto &set) {
        return std::any_of(set.changes.begin(), set.changes.end(),
                           [](const TMUnlimiterParameterChange &change) {
                               return BlockSwitchOf(change).has_value();
                           });
    });
}

// A function of the map's scripts as a trigger group names it: the module, 0
// for the one without a name or that of the named ones + 1, and which of the
// module's functions outside classes. Without a script the module is -1.
struct ScriptReference {
    std::uint32_t module = 0u;
    std::uint32_t function = 0u;
};

// A map's modules once they are linked.
class ScriptModules {
public:
    // Its length is not stored: what follows cannot be found when it cannot be
    // read. Moves the cursor behind the module.
    bool Read(Cursor &cursor, const std::uint8_t *body) {
        const std::uint8_t flags = cursor.U8();
        const bool main = (flags & 2u) != 0u;
        std::string name = main ? std::string{} : cursor.Text();
        if (!cursor.Good()) return true;
        auto code = std::make_unique<scripts::ScriptModule>();
        if ((flags & 1u) == 0u) {  // else there is no code: often in the main one
            any_ = true;
            std::size_t offset = cursor.Offset();
            if (!scripts::ReadScriptModule(body, cursor.End(), &offset,
                                           code.get())) {
                return false;
            }
            cursor.SetOffset(offset);
        }
        if (main) {
            main_ = modules_.size();
        } else {
            named_.push_back(modules_.size());
        }
        modules_.push_back({std::move(name), std::move(code)});
        return true;
    }

    bool Any() const { return any_; }

    // Null when they need something that is not known here.
    std::shared_ptr<TMUnlimiterMapScripts> Link() {
        std::vector<scripts::LinkedModule> linked;
        for (std::size_t index = 0u; index < modules_.size(); ++index) {
            linked.push_back({modules_[index].code.get(), index == main_});
        }
        scripts::LinkedScripts program;
        std::string problem;
        if (!scripts::LinkScripts(linked, &program, &problem)) return nullptr;
        auto result = std::make_shared<TMUnlimiterMapScripts>();
        result->image = std::move(program.image);
        result->functions = std::move(program.functions);
        result->properties = std::move(program.properties);
        result->curveClass = program.curveClass;
        for (const Module &module : modules_) {
            result->moduleNames.push_back(module.name);
        }
        firstFunctions_ = std::move(program.firstFunctions);
        return result;
    }

    // The number of a function in the linked program.
    std::uint32_t Find(const ScriptReference &reference) const {
        constexpr std::uint32_t none = TMUnlimiterTriggerGroup::None;
        if (reference.module > named_.size()) return none;
        const std::size_t index = reference.module == 0u
                                          ? main_
                                          : named_[reference.module - 1u];
        if (index >= firstFunctions_.size()) return none;
        const std::vector<std::int32_t> &functions =
                modules_[index].code->globalFunctions;
        if (reference.function >= functions.size()) return none;
        return firstFunctions_[index] +
               static_cast<std::uint32_t>(functions[reference.function]);
    }

private:
    struct Module {
        std::string name;
        std::unique_ptr<scripts::ScriptModule> code;
    };
    std::vector<Module> modules_;
    bool any_ = false;
    std::size_t main_ = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> named_;
    std::vector<std::uint32_t> firstFunctions_;
};

// What a trigger group does on entering, inside and leaving. The kinds of
// thing the group holds are added to `contents`.
TMUnlimiterTriggerGroup ReadTriggerGroup(Cursor &cursor,
                                         const ScriptModules &modules,
                                         std::uint32_t &contents) {
    TMUnlimiterTriggerGroup group;
    group.name = cursor.Text();
    const std::uint8_t flags = cursor.U8();
    const auto readScript = [&](std::uint32_t &script) {
        ScriptReference reference;
        reference.module = cursor.U32();
        // Left empty in the editor.
        if (reference.module == 0xffffffffu) return;
        reference.function = cursor.U32();
        script = modules.Find(reference);
        contents |= TMUnlimiterScripts;
    };
    if ((flags & 1u) != 0u) {
        if (cursor.U8() == 0u) {
            const std::uint8_t condition = cursor.U8();
            if (condition > static_cast<std::uint8_t>(
                                    EMediaClipCondition::NotYetStarted)) {
                cursor.Fail();
                return group;
            }
            group.condition = static_cast<EMediaClipCondition>(condition);
            if (condition != 0u) group.value = cursor.Real();
        } else {
            readScript(group.conditionScript);
        }
    }
    const auto readEvent = [&](std::uint8_t event, std::uint32_t &set,
                               std::uint32_t &script) {
        if ((flags & event) == 0u) return;
        if (cursor.U8() == 0u) {
            set = cursor.U32();
            contents |= TMUnlimiterTriggers;
        } else {
            readScript(script);
        }
    };
    readEvent(2u, group.enter, group.enterScript);
    readEvent(4u, group.inside, group.insideScript);
    readEvent(8u, group.leave, group.leaveScript);
    return group;
}

void ReadPlacement20(Cursor &cursor, std::uint32_t flags,
                     TMUnlimiterBlockChange &change,
                     std::uint32_t &contents) {
    if ((flags & 1u) != 0u) change.offset = cursor.Real3();
    if ((flags & 2u) != 0u) change.rotation = cursor.Real3();
    if ((flags & 4u) != 0u) change.scale = cursor.Real3();
    if ((flags & 8u) != 0u) {
        const std::uint8_t kind = cursor.U8();
        const std::uint8_t wave = kind & 7u;
        if (wave > static_cast<std::uint8_t>(
                           TMUnlimiterMotion::Wave::SawDown)) {
            cursor.Fail();
            return;
        }
        contents |= TMUnlimiterMovingBlocks;
        auto motion = std::make_shared<TMUnlimiterMotion>();
        motion->wave = static_cast<TMUnlimiterMotion::Wave>(wave);
        motion->byScript = (kind & 8u) != 0u;
        motion->keys.resize(motion->byScript
                                    ? 0u
                                    : cursor.Count(MaximumEntries, 28u));
        for (TMUnlimiterMotion::Key &key : motion->keys) {
            key.timeMs = cursor.U32();
            key.position = cursor.Real3();
            key.rotation = cursor.Real3();
        }
        std::stable_sort(motion->keys.begin(), motion->keys.end(),
                         [](const TMUnlimiterMotion::Key &left,
                            const TMUnlimiterMotion::Key &right) {
                             return left.timeMs < right.timeMs;
                         });
        change.motion = std::move(motion);
    }
}

std::vector<std::uint32_t> ReadIndices(Cursor &cursor) {
    std::vector<std::uint32_t> indices(cursor.Count(MaximumEntries, 4u));
    for (std::uint32_t &index : indices) index = cursor.U32();
    return indices;
}

// A block as the map's scripts see it.
TMUnlimiterScriptBlock ScriptBlock(const TMUnlimiterBlockChange &change,
                                   std::vector<std::uint32_t> groups) {
    const auto any = [](const GmVec3 &value) {
        return value.x != 0.0f || value.y != 0.0f || value.z != 0.0f;
    };
    TMUnlimiterScriptBlock block;
    block.change = change;
    block.hasOffset = any(change.offset);
    block.hasRotation = any(change.rotation);
    block.hasScale = change.HasScale();
    block.hasOrigin = any(change.origin);
    block.groups = std::move(groups);
    return block;
}

// `scriptBlocks` is null in a map without scripts.
void ReadBlocks20(Cursor &cursor, const TMUnlimiterArchive &archive,
                  const std::vector<std::uint32_t> &triggerGroups,
                  std::vector<TMUnlimiterScriptBlock> *scriptBlocks,
                  TMUnlimiterMapData &data) {
    std::uint32_t &contents = data.settings.contents;
    const std::uint32_t count = cursor.Count(MaximumBlocks, 14u);
    data.blocks.reserve(count);
    for (std::uint32_t index = 0u; index < count && cursor.Good(); ++index) {
        TMUnlimiterMapBlock block;
        const std::uint8_t type = cursor.U8();
        if (type == 1u) {
            TMUnlimiterTriggerBlock trigger;
            for (std::uint32_t &axis : trigger.coordinate) axis = cursor.U32();
            trigger.direction = cursor.U8();
            const std::uint32_t groups = cursor.Count(MaximumEntries, 4u);
            for (std::uint32_t group = 0u; group < groups && cursor.Good();
                 ++group) {
                const std::uint32_t number = cursor.U32();
                if (number >= triggerGroups.size()) {
                    cursor.Fail();
                    return;
                }
                contents |= triggerGroups[number];
                trigger.groups.push_back(number);
            }
            const std::uint8_t flags = cursor.U8();
            std::uint32_t moves = 0u;
            trigger.change.version = ETMUnlimiterVersion::V20;
            ReadPlacement20(cursor, flags, trigger.change, moves);
            if (scriptBlocks != nullptr) {
                std::vector<std::uint32_t> blockGroups;
                if ((flags & 0x10u) != 0u) blockGroups = ReadIndices(cursor);
                TMUnlimiterScriptBlock seen =
                        ScriptBlock(trigger.change, std::move(blockGroups));
                std::copy(std::begin(trigger.coordinate),
                          std::end(trigger.coordinate), seen.coordinate);
                seen.direction = trigger.direction;
                seen.trigger = true;
                trigger.block =
                        static_cast<std::uint32_t>(scriptBlocks->size());
                scriptBlocks->push_back(std::move(seen));
            } else if ((flags & 0x10u) != 0u) {
                static_cast<void>(ReadIndices(cursor));
            }
            if (groups != 0u) {
                if (moves != 0u) contents |= TMUnlimiterMovingTriggers;
                data.clips.triggerBlocks.push_back(std::move(trigger));
            }
            continue;
        }
        if (type == 0u) {
            ReadGameBlock(cursor, false, archive, block);
        } else if (type == 2u) {
            contents |= TMUnlimiterCustomBlocks;
            ReadCustomBlock(cursor, archive, block);
        } else if (type == 3u) {
            ReadEmbeddedBlock(cursor, data, block);
        } else {
            cursor.Fail();
            return;
        }
        const std::uint32_t flags = cursor.U16();
        TMUnlimiterBlockChange &change = block.change;
        ReadPlacement20(cursor, flags, change, contents);
        if ((flags & 0x10u) != 0u) change.origin = cursor.Real3();
        std::vector<std::uint32_t> blockGroups;
        if ((flags & 0x20u) != 0u) blockGroups = ReadIndices(cursor);
        change.invisible = (flags & 0x80u) != 0u;
        change.noCollision = (flags & 0x100u) != 0u;
        const bool dynamic = (flags & 0x40u) != 0u;
        const std::uint32_t spawn = (flags >> 9u) & 3u;
        if (spawn == 1u) {
            change.spawn = ETMUnlimiterSpawn::OwnPoint;
            change.spawnPosition = cursor.Real3();
            change.spawnRotation = cursor.Real3();
        } else if (spawn == 2u) {
            change.spawn = ETMUnlimiterSpawn::WithBlock;
        }
        const std::uint32_t respawn = (flags >> 11u) & 3u;
        if (respawn == 1u) change.respawn = ETMUnlimiterRespawn::Always;
        if (respawn == 2u) change.respawn = ETMUnlimiterRespawn::Never;
        const std::uint32_t trigger = (flags >> 13u) & 3u;
        change.noTrigger = trigger == 1u || trigger == 2u;
        change.noCheckpoint = trigger == 1u;
        if (scriptBlocks != nullptr) {
            TMUnlimiterScriptBlock seen =
                    ScriptBlock(change, std::move(blockGroups));
            seen.name = block.name;
            seen.collection = block.collection;
            seen.author = block.custom ? block.author : "Nadeo";
            std::copy(std::begin(block.coordinate), std::end(block.coordinate),
                      seen.coordinate);
            seen.direction = block.direction;
            seen.dynamic = dynamic;
            seen.spawnMethod = static_cast<std::uint8_t>(spawn);
            seen.triggerMethod = static_cast<std::uint8_t>(trigger);
            seen.respawnMethod = static_cast<std::uint8_t>(respawn);
            seen.placement = static_cast<std::uint32_t>(data.blocks.size());
            scriptBlocks->push_back(std::move(seen));
        }
        // Only an unscaled block that the map marks as one that changes moves.
        if (!dynamic || change.HasScale()) change.motion = nullptr;
        data.blocks.push_back(std::move(block));
    }
}

// The mod's own archive has a version, which the chunk's number gives.
constexpr std::uint32_t FlagsVersion20 = 1u;
constexpr std::uint32_t ModelBytesVersion20 = 2u;

struct EmbeddedBlockReader {
    Cursor &cursor;
    const TMUnlimiterArchive &archive;
    std::uint32_t version;
    StaticSolidLooseTreeReader trees;
    StaticSolidLooseTrees &solids;
    // Where `solids.bytes` starts in the map's body.
    std::size_t begin;

    // The number of the solid's tree.
    std::uint32_t Solid(bool required) {
        if (!cursor.Good()) return TMUnlimiterEmbeddedBlocks::NoSolid;
        std::vector<std::string> names = archive.names();
        std::size_t offset = cursor.Offset();
        StaticSolidLooseTrees::Tree tree;
        tree.offset = offset - begin;
        tree.nameCount = names.size();
        const std::optional<std::uint32_t> node = trees.Read(&offset, &names);
        if (!node.has_value() || !archive.setNames(names) ||
            (required && *node == StaticSolidLooseTrees::NoNode)) {
            cursor.Fail();
            return TMUnlimiterEmbeddedBlocks::NoSolid;
        }
        cursor.SetOffset(offset);
        if (*node == StaticSolidLooseTrees::NoNode) {
            return TMUnlimiterEmbeddedBlocks::NoSolid;
        }
        tree.node = *node;
        solids.trees.push_back(tree);
        return static_cast<std::uint32_t>(solids.trees.size() - 1u);
    }

    std::vector<TMUnlimiterEmbeddedBlocks::Model> Models(BlockRaceRole role) {
        constexpr std::uint32_t maximum = 64u;
        const std::uint32_t count = cursor.U8();
        if (count > maximum) cursor.Fail();
        std::vector<TMUnlimiterEmbeddedBlocks::Model> models;
        for (std::uint32_t i = 0u; i < count && cursor.Good(); ++i) {
            const bool triggers = role == BlockRaceRole::FinishLine ||
                                  role == BlockRaceRole::Checkpoint ||
                                  role == BlockRaceRole::StartFinishLine;
            TMUnlimiterEmbeddedBlocks::Model model;
            model.solid = Solid(triggers);
            if (triggers) model.trigger = Solid(true);
            if (version >= ModelBytesVersion20 &&
                model.solid != TMUnlimiterEmbeddedBlocks::NoSolid) {
                cursor.U8();
            }
            models.push_back(model);
        }
        return models;
    }

    std::vector<GmNat3> Cells(std::uint32_t count) {
        std::vector<GmNat3> cells;
        for (std::uint32_t i = 0u; i < count && cursor.Good(); ++i) {
            const std::uint32_t x = cursor.U32();
            const std::uint32_t y = cursor.U32();
            const std::uint32_t z = cursor.U32();
            constexpr std::uint32_t farthest = 255u;
            if (x > farthest || y > farthest || z > farthest) cursor.Fail();
            cells.push_back({x, y, z});
        }
        return cells;
    }

    TMUnlimiterEmbeddedBlocks::Type Type() {
        TMUnlimiterEmbeddedBlocks::Type type;
        std::size_t offset = cursor.Offset();
        if (!cursor.Good() || !archive.readName(&offset, &type.name) ||
            !archive.readName(&offset, &type.author)) {
            cursor.Fail();
            return type;
        }
        cursor.SetOffset(offset);
        constexpr std::uint32_t classic = 2u;
        constexpr std::uint32_t road = 3u;
        std::uint32_t kind = classic;
        if (version >= FlagsVersion20) {
            const std::uint32_t flags = cursor.U8();
            kind = flags & 7u;
            const std::uint32_t role = (flags >> 3u) & 7u;
            if (role > static_cast<std::uint32_t>(
                               BlockRaceRole::StartFinishLine)) {
                cursor.Fail();
            }
            type.role = static_cast<BlockRaceRole>(role);
            if ((flags & 0x40u) != 0u) {  // its picture
                const std::size_t width = cursor.U8();
                cursor.Skip(width * cursor.U8() * 4u);
            }
        } else {
            cursor.Skip(4u);
            const std::uint32_t role = cursor.U8();
            kind = cursor.U8();
            if (role > static_cast<std::uint32_t>(
                               BlockRaceRole::StartFinishLine)) {
                cursor.Fail();
            }
            type.role = static_cast<BlockRaceRole>(role);
        }
        if (kind != classic && kind != road) cursor.Fail();
        type.road = kind == road;
        for (int i = 0; i < (type.road ? 6 : 1) && cursor.Good(); ++i) {
            type.ground.variants.push_back(Models(type.role));
            type.air.variants.push_back(Models(type.role));
        }
        for (TMUnlimiterEmbeddedBlocks::Placed *placed :
             {&type.ground, &type.air}) {
            placed->spawnPosition = cursor.Real3();
            placed->spawnRotation = cursor.Real3();
        }
        if (version >= FlagsVersion20) {
            const std::uint32_t ground = cursor.Count(MaximumEntries, 12u);
            const std::uint32_t air = cursor.Count(MaximumEntries, 12u);
            type.ground.cells = Cells(ground);
            type.air.cells = Cells(air);
        } else {
            type.ground.cells = type.air.cells = {{0u, 0u, 0u}};
        }
        return type;
    }
};

// The files of the game that an archive of the mod uses.
std::vector<StaticSolidLooseTrees::File> ReadFiles20(Cursor &cursor) {
    std::vector<StaticSolidLooseTrees::File> files(
            cursor.Count(MaximumEntries, 8u));
    for (StaticSolidLooseTrees::File &file : files) {
        file.node = cursor.U32();
        file.path = cursor.Text();
    }
    return files;
}

bool ReadVersion20(Cursor &cursor, const std::uint8_t *body,
                   std::uint32_t version, const TMUnlimiterArchive &archive,
                   TMUnlimiterMapData &data) {
    TMUnlimiterMapSettings &settings = data.settings;
    data.replacesBlocks = true;
    const std::uint16_t flags = cursor.U16();
    settings.decoration = static_cast<ETMUnlimiterDecoration>(flags & 3u);
    settings.noPylons = (flags & 0x10u) != 0u;
    settings.emptyTrackBase = (flags & 0x20u) != 0u;
    settings.carsCollide = (flags & 0x40u) != 0u;
    if ((flags & 0x80u) != 0u) settings.contents |= TMUnlimiterRandomStart;
    settings.motionFromRaceStart = (flags & 0x200u) != 0u;
    if (settings.decoration != ETMUnlimiterDecoration::Nothing) {
        if ((flags & 4u) != 0u) settings.decorationOffset = cursor.Real3();
        if ((flags & 8u) != 0u) settings.decorationScale = cursor.Real3();
    }
    const std::uint32_t moduleCount = cursor.Count(MaximumEntries, 1u);
    ScriptModules modules;
    for (std::uint32_t index = 0u; index < moduleCount && cursor.Good();
         ++index) {
        if (!modules.Read(cursor, body)) {
            settings.contents |= TMUnlimiterScripts;
            settings.blocksMissing = true;
            return true;
        }
    }
    std::shared_ptr<TMUnlimiterMapScripts> mapScripts;
    if (cursor.Good() && modules.Any()) {
        settings.contents |= TMUnlimiterScripts;
        mapScripts = modules.Link();
    }
    const std::uint32_t sets = cursor.Count(MaximumEntries, 8u);
    for (std::uint32_t index = 0u; index < sets && cursor.Good(); ++index) {
        data.clips.parameterSets.push_back(
                ReadParameterSet20(cursor, archive));
    }
    if (!modules.Any() && SwitchesBlocks(data.clips.parameterSets)) {
        mapScripts = std::make_shared<TMUnlimiterMapScripts>();
    }
    std::vector<std::uint32_t> triggerGroups(
            cursor.Count(MaximumEntries, 5u));
    for (std::uint32_t &contents : triggerGroups) {
        data.clips.triggerGroups.push_back(
                ReadTriggerGroup(cursor, modules, contents));
    }
    const std::uint32_t blockGroups = cursor.Count(MaximumEntries, 4u);
    for (std::uint32_t index = 0u; index < blockGroups && cursor.Good();
         ++index) {
        std::string name = cursor.Text();
        if (mapScripts != nullptr) mapScripts->blockGroups.push_back(std::move(name));
    }
    const std::uint32_t embedded = cursor.Count(MaximumEntries, 16u);
    std::vector<StaticSolidLooseTrees::File> files = ReadFiles20(cursor);
    const std::uint8_t textures = cursor.U8();
    for (const std::uint8_t texture : {1u, 2u, 4u, 8u}) {
        if ((textures & texture) != 0u) cursor.U32();
    }
    const std::uint32_t images = cursor.Count(MaximumEntries, 16u);
    for (std::uint32_t index = 0u; index < images && cursor.Good(); ++index) {
        cursor.U32();
        cursor.SkipText();
        cursor.SkipText();
        cursor.Skip(std::size_t{cursor.Count(MaximumEntries, 6u)} * 6u);
    }
    if (embedded != 0u) {
        settings.contents |= TMUnlimiterCustomBlocks;
        auto blocks = std::make_shared<TMUnlimiterEmbeddedBlocks>();
        blocks->solids.files = std::move(files);
        const std::size_t begin = cursor.Offset();
        EmbeddedBlockReader reader{
                cursor, archive, version,
                {body, cursor.End(), blocks->solids.files},
                blocks->solids, begin};
        for (std::uint32_t index = 0u; index < embedded && cursor.Good();
             ++index) {
            blocks->types.push_back(reader.Type());
        }
        if (!cursor.Good()) return false;
        blocks->solids.names = archive.names();
        blocks->solids.bytes.assign(body + begin, body + cursor.Offset());
        data.embeddedBlocks = std::move(blocks);
    }
    const std::uint32_t vehicles = cursor.Count(MaximumEntries, 12u);
    for (std::uint32_t index = 0u; index < vehicles * 3u && cursor.Good();
         ++index) {
        // Its name, its environment and its author.
        std::string name;
        std::size_t offset = cursor.Offset();
        if (!archive.readName(&offset, &name)) {
            cursor.Fail();
            break;
        }
        cursor.SetOffset(offset);
        if (index % 3u == 0u) data.clips.cars.push_back(std::move(name));
    }
    ReadBlocks20(cursor, archive, triggerGroups,
                 mapScripts != nullptr ? &mapScripts->blocks : nullptr, data);
    if (!cursor.Good() || !cursor.AtEnd()) return false;
    data.clips.scripts = std::move(mapScripts);
    return true;
}

// 1.3's chunk is scrambled with its own length.
std::vector<std::uint8_t> Unscramble(const std::uint8_t *data,
                                     std::size_t size) {
    std::vector<std::uint8_t> plain(size);
    const std::uint32_t length = static_cast<std::uint32_t>(size);
    for (std::uint32_t index = 0u; index < length; ++index) {
        std::uint32_t mask = length * (length * 2u - index);
        mask ^= 0xead9c8b3u;
        mask += index * 3u % 0x7fu;
        if (index % 5u < 2u) mask = ~mask;
        plain[index] = static_cast<std::uint8_t>(~(data[index] ^ mask));
    }
    return plain;
}

bool ReadVersion13(Cursor &cursor, TMUnlimiterMapData &data) {
    TMUnlimiterMapSettings &settings = data.settings;
    settings.version = ETMUnlimiterVersion::V13;
    const std::uint16_t flags = cursor.U16();
    settings.vanillaMode = (flags & 0x20u) != 0u;
    settings.emptyTrackBase = (flags & 0x10u) != 0u;
    settings.noPylons = (flags & 0x200u) != 0u;
    if ((flags & 1u) != 0u) {
        settings.decoration = ETMUnlimiterDecoration::SkyOnly;
    }
    if ((flags & 0x100u) != 0u) {
        settings.decoration = ETMUnlimiterDecoration::Background;
    }
    if ((flags & 4u) != 0u) {
        settings.decoration = ETMUnlimiterDecoration::Nothing;
    } else {
        if ((flags & 2u) != 0u) settings.decorationOffset = cursor.Real3();
        if ((flags & 8u) != 0u) settings.decorationScale = cursor.Real3();
    }
    const std::uint32_t count = cursor.Count(MaximumBlocks, 6u);
    data.changes.reserve(count);
    for (std::uint32_t index = 0u; index < count && cursor.Good(); ++index) {
        TMUnlimiterMapData::Change entry;
        entry.block = cursor.U32();
        const std::uint16_t block = cursor.U16();
        if ((block & 1u) != 0u) {
            for (std::uint8_t &step : entry.farther) step = cursor.U8();
        }
        TMUnlimiterBlockChange &change = entry.change;
        change.vanillaTerrain = (block & 0x20u) != 0u;
        if (!change.vanillaTerrain) {
            if ((block & 2u) != 0u) change.offset = cursor.Real3();
            if ((block & 4u) != 0u) change.rotation = cursor.Real3();
            if ((block & 8u) != 0u) change.scale = cursor.Real3();
            if ((block & 0x4000u) != 0u) cursor.SkipText();
            change.inverted = (block & 0x10u) != 0u;
            if ((block & 0x40u) != 0u) {
                change.spawn = ETMUnlimiterSpawn::WithBlock;
            }
            change.noTrigger = change.noCheckpoint = (block & 0x1000u) != 0u;
            change.invisible = (block & 0x100u) != 0u;
            change.noCollision = (block & 0x200u) != 0u;
            change.classicMode = (block & 0x400u) != 0u;
            change.classicTerrain = (block & 0x800u) != 0u;
        }
        data.changes.push_back(entry);
    }
    return cursor.Good();
}

constexpr std::uint32_t ClipGroupClass = 0x0307a000u;
constexpr std::uint32_t ClipGroupChunk = 0x0307a003u;
constexpr std::uint32_t ClipListVersion = 10u;
constexpr std::uint32_t FirstPlainChunk = 0x01000000u;
constexpr std::uint32_t NoReference = 0xffffffffu;

// A trigger as the game stores it. TMUnlimiter 0.7 puts two effects into the
// reference block of the editor: x and y, z and the direction.
struct StoredTrigger {
    MediaClipTrigger trigger;
    std::uint32_t effect[2] = {};
    float value[2] = {};
};

bool ReadTriggers(Cursor &cursor, std::uint32_t count,
                  std::vector<StoredTrigger> *out) {
    out->clear();
    for (std::uint32_t index = 0u; index < count && cursor.Good(); ++index) {
        StoredTrigger stored;
        for (int slot = 0; slot < 2; ++slot) {
            stored.effect[slot] = cursor.U32();
            stored.value[slot] = cursor.Real();
        }
        const std::uint32_t condition = cursor.U32();
        if (condition > static_cast<std::uint32_t>(
                                EMediaClipCondition::NotYetStarted)) {
            return false;
        }
        stored.trigger.condition = static_cast<EMediaClipCondition>(condition);
        stored.trigger.value = cursor.Real();
        std::vector<GmNat3> cells(cursor.Count(MaximumBlocks, 12u));
        for (GmNat3 &cell : cells) {
            cell.x = cursor.U32();
            cell.y = cursor.U32();
            cell.z = cursor.U32();
        }
        stored.trigger.cells = std::move(cells);
        out->push_back(std::move(stored));
    }
    return cursor.Good() && cursor.U32() == Facade && cursor.Good();
}

// The editor's block coordinates, read as the value of an effect, are numbers
// far below any that a map would use.
bool IsEffectValue(float value) {
    return value == 0.0f ||
           (std::isfinite(value) && std::fabs(value) > 1.0e-30f);
}

bool EffectsOfTrigger(const StoredTrigger &stored, EffectSet *out) {
    out->clear();
    for (int slot = 0; slot < 2; ++slot) {
        if (stored.effect[slot] == NoReference) continue;
        TMUnlimiterClipEffect entry;
        entry.value = stored.value[slot];
        if (!IsEffectValue(entry.value) ||
            !EffectByList(ETMUnlimiterVersion::V07,
                          stored.effect[slot] & 0xffffu,
                          stored.effect[slot] >> 16u, &entry.effect)) {
            return false;
        }
        out->push_back(std::move(entry));
    }
    return !out->empty();
}

}  // namespace

bool ReadTMUnlimiterChunk(const std::uint8_t *body, std::size_t offset,
                          std::size_t size, std::uint32_t chunkId,
                          bool stadium, const TMUnlimiterArchive &archive,
                          TMUnlimiterMapData *out) {
    TMUnlimiterMapData data;
    if (chunkId == TMUnlimiter13Chunk) {
        const std::vector<std::uint8_t> plain =
                Unscramble(body + offset, size);
        Cursor cursor(plain.data(), 0u, plain.size());
        if (!ReadVersion13(cursor, data)) return false;
    } else {
        Cursor cursor(body, offset, offset + size);
        const std::uint8_t version = cursor.U8();
        if (!cursor.Good() ||
            version > static_cast<std::uint8_t>(ETMUnlimiterVersion::V20)) {
            return false;
        }
        data.settings.version = static_cast<ETMUnlimiterVersion>(version);
        data.settings.savedByVersion20 = true;
        const bool read =
                data.settings.version == ETMUnlimiterVersion::None ||
                (data.settings.version == ETMUnlimiterVersion::V20
                         ? ReadVersion20(cursor, body,
                                         chunkId - TMUnlimiter20FirstChunk,
                                         archive, data)
                         : ReadOldVersions(cursor, stadium, archive, data));
        if (!read) return false;
    }
    NoteContents(data);
    *out = std::move(data);
    return true;
}

bool ReadTMUnlimiterOldChunk(const std::uint8_t *body, std::size_t bodySize,
                             std::size_t *offset, TMUnlimiterMapData *out) {
    TMUnlimiterMapData data;
    TMUnlimiterMapSettings &settings = data.settings;
    Cursor cursor(body, *offset, bodySize);
    const std::uint8_t version = cursor.U8();
    if (version != 1u && version != 2u) return false;
    const bool tenths = version == 2u;
    settings.version =
            tenths ? ETMUnlimiterVersion::V12 : ETMUnlimiterVersion::V11;
    settings.decorationOffset = Offset(cursor, false);
    if (cursor.U8() != 0u) {
        settings.decoration = ETMUnlimiterDecoration::SkyOnly;
    }
    data.oldIndices = true;
    const std::uint32_t count = cursor.Count(MaximumBlocks, 23u);
    data.changes.reserve(count);
    for (std::uint32_t index = 0u; index < count && cursor.Good(); ++index) {
        TMUnlimiterMapData::Change entry;
        entry.block = cursor.U32();
        for (std::uint8_t &step : entry.farther) step = cursor.U8();
        entry.change.inverted = cursor.U8() != 0u;
        entry.change.offset = Offset(cursor, tenths);
        entry.change.rotation =
                tenths ? Offset(cursor, true) : FiveDegreeSteps(cursor);
        data.changes.push_back(entry);
    }
    const std::uint32_t clips = cursor.Count(MaximumEntries, 9u);
    for (std::uint32_t index = 0u; index < clips && cursor.Good(); ++index) {
        const std::uint32_t clip = cursor.U32();
        if (cursor.U8() == 0u) {
            EffectSet effects;
            for (int slot = 0; slot < 4; ++slot) {
                const std::uint32_t list = cursor.U8();
                const std::uint32_t number = cursor.U8();
                TMUnlimiterClipEffect entry;
                entry.value = cursor.Real();
                // Both count from 1; no effect of the car has the number 12.
                const std::uint32_t skipped =
                        list == 1u && number > 12u ? 2u : 1u;
                if (list != 0u && number != 0u &&
                    !(list == 1u && number == 12u) &&
                    EffectByList(settings.version, list - 1u,
                                 number - skipped, &entry.effect)) {
                    effects.push_back(std::move(entry));
                }
            }
            AddClip(clip, std::move(effects), data);
        } else {
            settings.contents |= TMUnlimiterScripts;
            cursor.SkipText();
        }
    }
    if (cursor.U32() != Facade || !cursor.Good()) return false;
    NoteContents(data);
    *offset = cursor.Offset();
    *out = std::move(data);
    return true;
}

bool CountsForOldIndex(const std::string &name, const std::string &collection,
                       const std::string &mapCollection) {
    // Block types the game places by itself: pylons and joined fields.
    static const std::set<std::string_view> automatic = {
            "AlpinePylonWood", "SpeedPylon", "IslandPylonMetal",
            "PylonStadium", "RallyFieldFenceAutoTShaped",
            "RallyFieldFenceAutoCorner", "RallyFieldFenceAutoCenter",
            "RallyFieldAuto", "BayBuilding2Pillar", "BayBuilding2",
            "BayBuilding1Pillar", "BayBuilding1", "BayAdvertBuilding1Pillar",
            "StadiumInflatableTube", "StadiumInflatableSupport",
            "StadiumInflatablePillar", "StadiumInflatableAdvert"};
    static const std::set<std::string_view> terrain = {
            "TundraHills", "SnowToSnow1", "SnowToSnow", "SnowToIce",
            "Snow2ToSnow3", "Snow1ToSnow2", "Ice0ToIce", "Hills",
            "AlpineTundra", "Snow3", "Snow2", "Snow1", "AlpineSnowBase",
            "Ice0", "Ice",
            "RockToRock", "DesertToRock", "DesertToRiver", "DesertToDesert2",
            "DesertToDesert", "SpeedToCanyon", "Desert2ToDesert3", "SpeedRock",
            "River", "Desert3", "Desert2", "SpeedBase", "Canyon",
            "RallyRockyGrassHills", "RallyRockyGrassCliffs", "HillsToHills",
            "Hills2ToHills3", "Hills1ToHills2", "ForestToLake",
            "ForestToHills1", "RallyRockyGrass", "RallyHills3", "RallyHills2",
            "RallyHills1", "RallyFlat", "Lake",
            "IslandHills6", "IslandHills", "IslandBeach", "IslandSea",
            "IslandGrass",
            "CoastWaterCliff", "CoastQuay", "CoastDirtCliff", "CoastSea",
            "CoastHarbor", "CoastDirt",
            "BayEsplanade", "BayDocks", "BaySea", "BayHarbor",
            "StadiumPool", "StadiumDirtHill", "StadiumDirtBorder",
            "StadiumWater", "StadiumGrass", "StadiumDirt"};
    return automatic.count(name) == 0u &&
           (collection != mapCollection || terrain.count(name) == 0u);
}

constexpr std::uint32_t ClipClass = 0x03079000u;
constexpr std::uint32_t ClipFirstChunk = 0x03079004u;
// The first 1.3 wrote them without the F at the end.
constexpr std::uint32_t ClipActionsChunk = 0x3f003000u;
constexpr std::uint32_t ClipScriptChunk = 0x3f004000u;
constexpr std::uint32_t ClipChunkEnding = 0xfu;
constexpr std::uint32_t SkippableChunk = 0x534b4950u;

// Version 1.3 saves the actions of a clip inside the clip, right behind its
// first chunk. `begin` to `end` holds the clips of one group in their order.
bool ReadClipActions(const std::uint8_t *body, std::size_t begin,
                     std::size_t end, std::uint32_t count,
                     TMUnlimiterMapData *out) {
    std::uint32_t clip = 0u;
    bool found = false;
    for (std::size_t at = begin; at + 24u <= end; ++at) {
        if (body[at] != (ClipClass & 0xffu)) continue;
        Cursor cursor(body, at, end);
        if (cursor.U32() != ClipClass || cursor.U32() != ClipFirstChunk) {
            continue;
        }
        cursor.Skip(4u);
        std::uint32_t chunk = cursor.U32();
        if ((chunk & ClipChunkEnding) == ClipChunkEnding) {
            chunk &= ~ClipChunkEnding;
        }
        if ((chunk == ClipActionsChunk || chunk == ClipScriptChunk) &&
            cursor.U32() == SkippableChunk) {
            found = true;
            const std::uint32_t size = cursor.U32();
            const std::size_t start = cursor.Offset();
            cursor.Skip(size);
            if (!cursor.Good()) return false;
            if (chunk == ClipScriptChunk) {
                const std::vector<std::uint8_t> saved =
                        Unscramble(body + start, size);
                Cursor script(saved.data(), 0u, saved.size());
                // Such a clip does not count as started; no map is known to
                // have one.
                const bool countsAsNone = script.U8() != 0u;
                std::vector<std::uint8_t> code = script.Bytes();
                if (countsAsNone || !script.Good() ||
                    out->settings.version != ETMUnlimiterVersion::V13) {
                    out->settings.contents |= TMUnlimiterScripts;
                } else {
                    AddClipScript(clip, std::move(code), *out);
                }
            } else {
                EffectSet effects;
                if (!ReadRunningActions(Unscramble(body + start, size),
                                        &effects)) {
                    return false;
                }
                AddClip(clip, std::move(effects), *out);
            }
        }
        ++clip;
    }
    return !found || clip == count;
}

// The clips of a group have no length and hold every kind of MediaTracker
// block. The triggers close the group, so they are found from there: the one
// place behind the clips where as many triggers as clips end the group.
bool ReadRaceClips(const std::uint8_t *body, std::size_t bodySize,
                   std::size_t offset, TMUnlimiterMapData *map) {
    TMUnlimiterClips *out = &map->clips;
    out->triggers.clear();
    const auto word = [&](std::size_t at) {
        Cursor cursor(body, at, bodySize);
        return cursor.U32();
    };
    std::size_t group = offset;
    const auto isGroup = [&](std::size_t at) {
        return body[at] == (ClipGroupClass & 0xffu) &&
               word(at) == ClipGroupClass && word(at + 4u) == ClipGroupChunk &&
               word(at + 8u) == ClipListVersion;
    };
    while (group + 16u <= bodySize && !isGroup(group)) ++group;
    if (group + 16u > bodySize) return true;
    const std::uint32_t count = word(group + 12u);
    if (count == 0u) return true;
    if (count > MaximumEntries) return false;
    std::vector<StoredTrigger> stored;
    std::size_t clipsEnd = 0u;
    std::size_t end = 0u;
    for (std::size_t at = group + 16u; at + 4u <= bodySize && end == 0u;
         ++at) {
        if (body[at] != (count & 0xffu) || word(at) != count) continue;
        Cursor cursor(body, at + 4u, bodySize);
        if (ReadTriggers(cursor, count, &stored)) {
            clipsEnd = at;
            end = cursor.Offset();
        }
    }
    if (end == 0u) return false;
    // The group for the end of the race has the next chunk behind it, the one
    // of the race a reference to that group.
    const std::uint32_t next = word(end);
    if (next >= FirstPlainChunk && next != NoReference) return true;

    const std::size_t known = out->clips.size();
    if (!ReadClipActions(body, group + 16u, clipsEnd, count, map)) {
        return false;
    }
    if (out->clips.size() != known &&
        map->settings.version == ETMUnlimiterVersion::None) {
        map->settings.version = ETMUnlimiterVersion::V13;
    }
    const bool readsTriggers = !out->Any();
    for (std::uint32_t index = 0u; index < count; ++index) {
        EffectSet effects;
        if (readsTriggers && EffectsOfTrigger(stored[index], &effects)) {
            out->clips.push_back({index, std::move(effects)});
            out->storedInTriggers = true;
        }
        out->triggers.push_back(std::move(stored[index].trigger));
    }
    return true;
}
