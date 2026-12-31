#include "engine/game/replay_challenge_map_input.h"
#include "engine/resources/block_info_catalog.h"
#include "engine/game/game_ctn_block_info.h"
#include <algorithm>
#include <limits>
#include <new>

CGameCtnReplayMapIdentifier::CGameCtnReplayMapIdentifier(
        std::string identifierName)
    : name(std::move(identifierName)) {}

const std::string &CGameCtnReplayMapIdentifier::Name() const {
    return name;
}

bool CGameCtnReplayMapIdentifier::HasName() const {
    return !name.empty();
}

bool CGameCtnReplayMapIdentifier::NameEquals(std::string_view expected) const {
    return std::string_view(name) == expected;
}

CGameCtnReplayBlockPlacementId CGameCtnReplayMapInputBlock::Id() const {
    return id;
}

const CGameCtnReplayMapIdentifier &
CGameCtnReplayMapInputBlock::Identifier() const {
    return identifier;
}

const CGameCtnReplayMapIdentifier &
CGameCtnReplayMapInputBlock::Collection() const {
    return collection;
}

ECardinalDir CGameCtnReplayMapInputBlock::Direction() const {
    return direction;
}

void CGameCtnReplayMapInputBlock::NormalizeDirection() {
    if (direction > ECardinalDir::East) {
        direction = ECardinalDir::North;
    }
}

const GmNat3 &CGameCtnReplayMapInputBlock::Coordinate() const {
    return coordinate;
}

const BlockPlacementState &CGameCtnReplayMapInputBlock::Placement() const {
    return placement;
}

const std::optional<TMUnlimiterBlockChange> &
CGameCtnReplayMapInputBlock::Change() const {
    return change;
}

void CGameCtnReplayMapInputBlock::SetChange(
        const TMUnlimiterBlockChange &value) {
    change = value;
}

void CGameCtnReplayMapInputBlock::ClearChange() {
    change.reset();
}

void CGameCtnReplayMapInputBlock::SetCoordinate(const GmNat3 &value) {
    coordinate = value;
}

const std::optional<std::string> &
CGameCtnReplayMapInputBlock::CustomAuthor() const {
    return customAuthor;
}

void CGameCtnReplayMapInputBlock::SetCustomAuthor(std::string value) {
    customAuthor = std::move(value);
}

CGameCtnReplayMapInputBlock::CGameCtnReplayMapInputBlock(
        CGameCtnReplayBlockPlacementId placementId,
        CGameCtnReplayMapIdentifier blockIdentifier,
        CGameCtnReplayMapIdentifier blockCollection,
        ECardinalDir blockDirection,
        GmNat3 blockCoordinate,
        BlockPlacementState blockPlacement)
    : id(placementId),
      identifier(std::move(blockIdentifier)),
      collection(std::move(blockCollection)),
      direction(blockDirection),
      coordinate(blockCoordinate),
      placement(std::move(blockPlacement)) {}

namespace {

// Whether the first block is the second one as a map file without TMUnlimiter's
// marks holds it: one byte per coordinate.
bool IsCopyOf(const CGameCtnReplayMapInputBlock &block,
              const CGameCtnReplayMapInputBlock &original) {
    const GmNat3 &at = block.Coordinate();
    const GmNat3 &marked = original.Coordinate();
    return block.Identifier().Name() == original.Identifier().Name() &&
           block.Direction() == original.Direction() &&
           at.x == (marked.x & 0xffu) && at.y == (marked.y & 0xffu) &&
           at.z == (marked.z & 0xffu);
}

// The game makes the clips between blocks anew whenever it loads a map: copies
// of a map have other ones, in other places of the list.
bool IsClip(const CGameCtnReplayMapInputBlock &block) {
    return block.Placement().CreatesMobil();
}

}  // namespace

bool CGameCtnReplayMapInput::Create(
        GmNat3 mapSize,
        CGameCtnReplayMapIdentifier mapDefaultCollection,
        CGameCtnReplayMapIdentifier mapDecorationMood,
        CGameCtnReplayMapIdentifier mapDecorationCollection,
        CGameCtnReplayMapIdentifier mapDecorationAuthor,
        std::vector<CGameCtnReplayMapInputBlock> mapBlocks,
        CGameCtnReplayMapInput *out) {
    if (out == nullptr) {
        return false;
    }
    for (CGameCtnReplayMapInputBlock &block : mapBlocks) {
        block.NormalizeDirection();
    }
    try {
        CGameCtnReplayMapInput input;
        input.size = mapSize;
        input.defaultCollection = std::move(mapDefaultCollection);
        input.decorationMood = std::move(mapDecorationMood);
        input.decorationCollection = std::move(mapDecorationCollection);
        input.decorationAuthor = std::move(mapDecorationAuthor);
        input.blocks = std::move(mapBlocks);
        *out = std::move(input);
    } catch (const std::bad_alloc &) {
        return false;
    }
    return true;
}

void CGameCtnReplayMapInput::Clear() {
    size = {};
    defaultCollection = {};
    decorationMood = {};
    decorationCollection = {};
    decorationAuthor = {};
    blocks.clear();
    world = EMapWorld::Game;
    tmunlimiter = {};
}

void CGameCtnReplayMapInput::SetTMUnlimiter(
        const TMUnlimiterMapSettings &value) {
    tmunlimiter = value;
}

const TMUnlimiterMapSettings &CGameCtnReplayMapInput::TMUnlimiter() const {
    return tmunlimiter;
}

bool CGameCtnReplayMapInput::TakeBlockMarks(
        const CGameCtnReplayMapInput &original) {
    if (tmunlimiter.version != ETMUnlimiterVersion::None ||
        original.tmunlimiter.version != ETMUnlimiterVersion::V07) {
        return false;
    }
    std::vector<CGameCtnReplayMapInputBlock> marked = blocks;
    auto from = original.blocks.begin();
    const auto skipClips = [&] {
        while (from != original.blocks.end() && IsClip(*from)) ++from;
    };
    for (CGameCtnReplayMapInputBlock &block : marked) {
        if (IsClip(block)) continue;
        skipClips();
        if (from == original.blocks.end() || !IsCopyOf(block, *from)) {
            return false;
        }
        block.SetCoordinate(from->Coordinate());
        if (from->Change()) block.SetChange(*from->Change());
        ++from;
    }
    skipClips();
    if (from != original.blocks.end()) return false;
    for (const CGameCtnReplayMapInputBlock &clip : original.blocks) {
        if (!IsClip(clip) || !clip.Change()) continue;
        for (CGameCtnReplayMapInputBlock &block : marked) {
            if (IsClip(block) && !block.Change() && IsCopyOf(block, clip)) {
                block.SetCoordinate(clip.Coordinate());
                block.SetChange(*clip.Change());
                break;
            }
        }
    }
    blocks = std::move(marked);
    tmunlimiter = original.tmunlimiter;
    return true;
}

void CGameCtnReplayMapInput::SetClips(TMUnlimiterClips value) {
    clips = std::move(value);
}

const TMUnlimiterClips &CGameCtnReplayMapInput::Clips() const {
    return clips;
}

void CGameCtnReplayMapInput::SetWorld(EMapWorld value) {
    world = value;
    if (IsTMUnlimiterWorld(world) ||
        tmunlimiter.version == ETMUnlimiterVersion::V20) {
        return;
    }
    const bool blocksMissing = tmunlimiter.blocksMissing;
    tmunlimiter = {};
    tmunlimiter.blocksMissing = blocksMissing;
    clips = {};
    for (CGameCtnReplayMapInputBlock &block : blocks) block.ClearChange();
}

EMapWorld CGameCtnReplayMapInput::World() const {
    return world;
}

void CGameCtnReplayMapInput::PlaceClassicTerrain(
        const BlockInfoCatalog &catalog) {
    // Version 2.0 knows the zones of every environment: its terrain is terrain.
    const std::string own = IsTMUnlimiterWorld(world) &&
                    tmunlimiter.version != ETMUnlimiterVersion::V20
            ? DefaultCollectionName()
            : std::string();
    for (CGameCtnReplayMapInputBlock &block : blocks) {
        TMUnlimiterBlockChange change =
                block.Change() ? *block.Change() : TMUnlimiterBlockChange{};
        if (!change.classicTerrain && own.empty()) continue;
        const BlockInfoCatalogEntry *entry =
                BuiltByTMUnlimiter() ? catalog.FindForBlock(block) : nullptr;
        const bool terrain =
                entry != nullptr && entry->blockType <= EBlockType::Frontier;
        if (change.classicTerrain && !terrain) {
            change.classicTerrain = false;
            block.SetChange(change);
        } else if (change.classicTerrain) {
            if (tmunlimiter.terrainStoredInPlace) continue;
            GmNat3 coordinate = block.Coordinate();
            coordinate.y -= entry->collectionLandZoneHeight.value_or(0u);
            block.SetCoordinate(coordinate);
        } else if (terrain && !own.empty() && !change.vanillaTerrain &&
                   (entry->collection != own ||
                    block.Identifier().NameEquals("IslandHills"))) {
            // The terrain of another environment is an ordinary block without
            // a mark of its own. It stands where the map puts it.
            change.classicTerrain = true;
            block.SetChange(change);
        }
    }
}

bool CGameCtnReplayMapInput::BuiltByTMUnlimiter() const {
    return IsTMUnlimiterWorld(world) ||
           tmunlimiter.version == ETMUnlimiterVersion::V20;
}

bool CGameCtnReplayMapInput::AlwaysOnGround(
        const CGameCtnBlockInfo &blockInfo) const {
    return IsTMUnlimiterWorld(world) && blockInfo.OnlyStandsOnGround();
}

bool CGameCtnReplayMapInput::StaysWithoutUnits(
        const CGameCtnReplayMapInputBlock &block,
        const CGameCtnBlockInfo &blockInfo,
        bool ground) const {
    return IsTMUnlimiterWorld(world) &&
           !blockInfo.UnitsFit(ground ? 1 : 0,
                               block.Coordinate(),
                               block.Direction(),
                               size);
}

const GmNat3 &CGameCtnReplayMapInput::Size() const {
    return size;
}

u32 CGameCtnReplayMapInput::BlockCount() const {
    return blocks.size() <= std::numeric_limits<u32>::max()
            ? static_cast<u32>(blocks.size())
            : std::numeric_limits<u32>::max();
}

bool CGameCtnReplayMapInput::Empty() const {
    return blocks.empty();
}

const std::vector<CGameCtnReplayMapInputBlock> &
CGameCtnReplayMapInput::Blocks() const {
    return blocks;
}

const CGameCtnReplayMapInputBlock *
CGameCtnReplayMapInput::BlockAt(u32 index) const {
    return index < blocks.size() ? &blocks[index] : nullptr;
}

const CGameCtnReplayMapInputBlock *
CGameCtnReplayMapInput::FindBlock(CGameCtnReplayBlockPlacementId id) const {
    // Mostly they are in the order of their numbers, which no two share.
    const auto inOrder = std::lower_bound(
            blocks.begin(), blocks.end(), id,
            [](const CGameCtnReplayMapInputBlock &block,
               CGameCtnReplayBlockPlacementId sought) {
                return block.Id().Ordinal() < sought.Ordinal();
            });
    if (inOrder != blocks.end() && inOrder->Id() == id) {
        return &*inOrder;
    }
    for (const CGameCtnReplayMapInputBlock &block : blocks) {
        if (block.Id() == id) {
            return &block;
        }
    }
    return nullptr;
}

const std::string &CGameCtnReplayMapInput::DefaultCollectionName() const {
    if (defaultCollection.HasName()) {
        return defaultCollection.Name();
    }
    for (const CGameCtnReplayMapInputBlock &block : blocks) {
        if (block.Collection().HasName()) {
            return block.Collection().Name();
        }
    }
    static const std::string empty;
    return empty;
}

const CGameCtnReplayMapIdentifier &
CGameCtnReplayMapInput::DecorationMood() const {
    return decorationMood;
}

const CGameCtnReplayMapIdentifier &
CGameCtnReplayMapInput::DecorationCollection() const {
    return decorationCollection;
}

const CGameCtnReplayMapIdentifier &
CGameCtnReplayMapInput::DecorationAuthor() const {
    return decorationAuthor;
}

bool ReplayMapAuthoredCoordinatesFit(
        const CGameCtnReplayMapInput &mapInput,
        const GmNat3 &mapSize) {
    if (mapSize.x == 0u || mapSize.y == 0u || mapSize.z == 0u) {
        return false;
    }
    for (const CGameCtnReplayMapInputBlock &block : mapInput.Blocks()) {
        const GmNat3 &coordinate = block.Coordinate();
        if (coordinate.x >= mapSize.x || coordinate.y >= mapSize.y ||
            coordinate.z >= mapSize.z) {
            return false;
        }
    }
    return true;
}

bool ReplayMapSizeIsSupported(const GmNat3 &mapSize) {
    constexpr std::uint64_t MaximumColumns = 0x40000u;
    constexpr std::uint64_t MaximumCells = 0x08000000u;
    const std::uint64_t columns =
            static_cast<std::uint64_t>(mapSize.x) * mapSize.z;
    return columns <= MaximumColumns &&
           (columns == 0u || mapSize.y <= MaximumCells / columns);
}

bool ReplayDecorationSizeMatchesMap(
        const CGameCtnReplayMapInput &mapInput,
        const GmNat3 &decorationSize) {
    if (!ReplayMapSizeIsSupported(decorationSize)) {
        return false;
    }
    const GmNat3 &serializedSize = mapInput.Size();
    return (serializedSize.x == decorationSize.x &&
            serializedSize.y == decorationSize.y &&
            serializedSize.z == decorationSize.z) ||
           ReplayMapAuthoredCoordinatesFit(mapInput, decorationSize);
}
