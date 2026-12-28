#ifndef TMNF_REPLAY_CHALLENGE_MAP_INPUT_H
#define TMNF_REPLAY_CHALLENGE_MAP_INPUT_H

#include "engine/core/engine_types.h"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/game/block_placement_state.h"
#include "engine/game/map_world.h"
#include "engine/game/tmunlimiter_clips.h"
#include "engine/game/tmunlimiter_map.h"
#include "engine/core/gm_types.h"
class CGameCtnBlockInfo;
struct TMUnlimiterEmbeddedBlocks;

class CGameCtnReplayMapIdentifier {
public:
    CGameCtnReplayMapIdentifier() = default;
    explicit CGameCtnReplayMapIdentifier(std::string name);

    const std::string &Name() const;
    bool HasName() const;
    bool NameEquals(std::string_view expected) const;

private:
    std::string name;
};

class CGameCtnReplayBlockPlacementId {
public:
    CGameCtnReplayBlockPlacementId() = default;
    explicit CGameCtnReplayBlockPlacementId(u32 ordinal) : ordinal_(ordinal) {}

    u32 Ordinal() const { return ordinal_; }
    bool operator==(const CGameCtnReplayBlockPlacementId &other) const {
        return ordinal_ == other.ordinal_;
    }
    bool operator!=(const CGameCtnReplayBlockPlacementId &other) const {
        return !(*this == other);
    }

private:
    u32 ordinal_ = 0u;
};

class CGameCtnReplayMapInputBlock {
public:
    CGameCtnReplayMapInputBlock() = default;
    CGameCtnReplayMapInputBlock(
            CGameCtnReplayBlockPlacementId id,
            CGameCtnReplayMapIdentifier identifier,
            CGameCtnReplayMapIdentifier collection,
            ECardinalDir direction,
            GmNat3 coordinate,
            BlockPlacementState placement);

    CGameCtnReplayBlockPlacementId Id() const;
    const CGameCtnReplayMapIdentifier &Identifier() const;
    const CGameCtnReplayMapIdentifier &Collection() const;
    ECardinalDir Direction() const;
    void NormalizeDirection();
    const GmNat3 &Coordinate() const;
    const BlockPlacementState &Placement() const;
    // What TMUnlimiter changed about the block; nothing for the game's own.
    const std::optional<TMUnlimiterBlockChange> &Change() const;
    void SetChange(const TMUnlimiterBlockChange &value);
    void ClearChange();
    void SetCoordinate(const GmNat3 &value);
    // TMUnlimiter: the author of a block type that is known to be no game's
    // own. Most maps only have the type's name.
    const std::optional<std::string> &CustomAuthor() const;
    void SetCustomAuthor(std::string value);

private:
    CGameCtnReplayBlockPlacementId id;
    CGameCtnReplayMapIdentifier identifier;
    CGameCtnReplayMapIdentifier collection;
    ECardinalDir direction = ECardinalDir::North;
    GmNat3 coordinate{};
    BlockPlacementState placement;
    std::optional<TMUnlimiterBlockChange> change;
    std::optional<std::string> customAuthor;
};

class BlockInfoCatalog;

struct CGameCtnReplayMapInput {
public:
    // Real maps hold blocks with a direction byte above 3 (TMUnlimiter's
    // placeholder has 255): they become north, the direction the block
    // rotations already take for them, so that no array is indexed by one.
    static bool Create(
            GmNat3 size,
            CGameCtnReplayMapIdentifier defaultCollection,
            CGameCtnReplayMapIdentifier decorationMood,
            CGameCtnReplayMapIdentifier decorationCollection,
            CGameCtnReplayMapIdentifier decorationAuthor,
            std::vector<CGameCtnReplayMapInputBlock> blocks,
            CGameCtnReplayMapInput *out);

    void Clear();

    // Not part of the map file: the world to build from it. The game knows
    // nothing of what TMUnlimiter up to 1.3 stored: in its world the map loses
    // that. Version 2.0 does not work without the mod, and keeps it.
    void SetWorld(EMapWorld value);
    EMapWorld World() const;
    // The game gives a map the size of its decoration, whatever the file says.
    void SetSize(const GmNat3 &value) { size = value; }
    void SetTMUnlimiter(const TMUnlimiterMapSettings &value);
    const TMUnlimiterMapSettings &TMUnlimiter() const;
    // Takes from the file the map was made in what TMUnlimiter 0.6 and 0.7 only
    // store there and a replay's copy of the map has lost: which blocks are
    // upside down, and heights above 255. False, and nothing changes, when
    // `original` holds none of it or has other blocks (clips aside).
    bool TakeBlockMarks(const CGameCtnReplayMapInput &original);
    // The race's clips; only kept when TMUnlimiter gives them effects.
    void SetClips(TMUnlimiterClips value);
    const TMUnlimiterClips &Clips() const;
    // The block types the map brings along; null when there are none.
    void SetEmbeddedBlocks(
            std::shared_ptr<const TMUnlimiterEmbeddedBlocks> value) {
        embeddedBlocks = std::move(value);
    }
    const TMUnlimiterEmbeddedBlocks *EmbeddedBlocks() const {
        return embeddedBlocks.get();
    }
    const std::shared_ptr<const TMUnlimiterEmbeddedBlocks> &
    SharedEmbeddedBlocks() const {
        return embeddedBlocks;
    }
    // TMUnlimiter: terrain types placed as ordinary blocks stand lower by their
    // terrain's height. The mark goes from blocks that are no terrain type, and
    // from all of them in a world without the mod.
    void PlaceClassicTerrain(const BlockInfoCatalog &catalog);
    // Whether TMUnlimiter builds the map, in an old version or in 2.0. Only then
    // it can hold blocks of other environments and other such content.
    bool BuiltByTMUnlimiter() const;
    // TMUnlimiter: a block type with units for the ground and none for the air
    // is on the ground whatever the terrain under it.
    bool AlwaysOnGround(const CGameCtnBlockInfo &blockInfo) const;
    // TMUnlimiter: a block with a unit outside the map stays, and attaches
    // none of its units. The game alone removes the block.
    bool StaysWithoutUnits(const CGameCtnReplayMapInputBlock &block,
                           const CGameCtnBlockInfo &blockInfo,
                           bool ground) const;

    const GmNat3 &Size() const;
    u32 BlockCount() const;
    bool Empty() const;
    const std::vector<CGameCtnReplayMapInputBlock> &Blocks() const;
    const CGameCtnReplayMapInputBlock *BlockAt(u32 index) const;
    const CGameCtnReplayMapInputBlock *FindBlock(
            CGameCtnReplayBlockPlacementId id) const;

    const std::string &DefaultCollectionName() const;
    const CGameCtnReplayMapIdentifier &DecorationMood() const;
    const CGameCtnReplayMapIdentifier &DecorationCollection() const;
    const CGameCtnReplayMapIdentifier &DecorationAuthor() const;
private:
    GmNat3 size{};
    CGameCtnReplayMapIdentifier defaultCollection;
    CGameCtnReplayMapIdentifier decorationMood;
    CGameCtnReplayMapIdentifier decorationCollection;
    CGameCtnReplayMapIdentifier decorationAuthor;
    std::vector<CGameCtnReplayMapInputBlock> blocks;
    EMapWorld world = EMapWorld::Game;
    TMUnlimiterMapSettings tmunlimiter;
    TMUnlimiterClips clips;
    std::shared_ptr<const TMUnlimiterEmbeddedBlocks> embeddedBlocks;
};

bool ReplayMapAuthoredCoordinatesFit(
        const CGameCtnReplayMapInput &mapInput,
        const GmNat3 &mapSize);

// Whether the world build can lay out its per-column grids: the sizes come
// from the file, and need no block to back them. TMUnlimiter maps reach 400
// cells a side.
bool ReplayMapSizeIsSupported(const GmNat3 &mapSize);
bool ReplayDecorationSizeMatchesMap(
        const CGameCtnReplayMapInput &mapInput,
        const GmNat3 &decorationSize);

#endif
