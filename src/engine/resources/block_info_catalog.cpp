#include "engine/resources/block_info_catalog.h"
#include <utility>
#include <new>

void BlockInfoCatalog::Clear() {
    entries_.clear();
}

bool BlockInfoCatalog::Add(BlockInfoCatalogEntry entry) {
    try {
        entries_.push_back(std::move(entry));
        return true;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

BlockInfoCatalogLandZoneHeightResult
BlockInfoCatalog::ApplyCollectionLandZoneHeights(
        const std::vector<BlockInfoCatalogLandZoneHeightAssignment> &
                assignments) {
    const auto matchesAssignment = [](
            const BlockInfoCatalogEntry &entry,
            const BlockInfoCatalogLandZoneHeightAssignment &assignment) {
        return entry.collection == assignment.collection &&
               (entry.identifier == assignment.identifier ||
                (!assignment.alternateIdentifier.empty() &&
                 entry.identifier == assignment.alternateIdentifier));
    };
    for (std::size_t index = 0u; index < assignments.size(); ++index) {
        const BlockInfoCatalogLandZoneHeightAssignment &assignment =
                assignments[index];
        const BlockInfoCatalogEntry *match = nullptr;
        std::size_t matchCount = 0u;
        for (const BlockInfoCatalogEntry &entry : entries_) {
            if (matchesAssignment(entry, assignment)) {
                match = &entry;
                ++matchCount;
            }
        }
        if (matchCount == 0u) {
            return BlockInfoCatalogLandZoneHeightResult::Missing;
        }
        if (matchCount != 1u) {
            return BlockInfoCatalogLandZoneHeightResult::Ambiguous;
        }
        for (std::size_t previous = 0u; previous < index; ++previous) {
            const BlockInfoCatalogLandZoneHeightAssignment &other =
                    assignments[previous];
            const BlockInfoCatalogEntry *otherMatch = nullptr;
            for (const BlockInfoCatalogEntry &entry : entries_) {
                if (matchesAssignment(entry, other)) {
                    otherMatch = &entry;
                    break;
                }
            }
            if (otherMatch != match) {
                continue;
            }
            if (other.blockType != assignment.blockType ||
                other.height != assignment.height) {
                return BlockInfoCatalogLandZoneHeightResult::Conflict;
            }
            return BlockInfoCatalogLandZoneHeightResult::Duplicate;
        }
        if (match->blockType != assignment.blockType) {
            return BlockInfoCatalogLandZoneHeightResult::TypeMismatch;
        }
        if (match->collectionLandZoneHeight.has_value() &&
            *match->collectionLandZoneHeight != assignment.height) {
            return BlockInfoCatalogLandZoneHeightResult::Conflict;
        }
    }

    for (const BlockInfoCatalogLandZoneHeightAssignment &assignment :
         assignments) {
        for (BlockInfoCatalogEntry &entry : entries_) {
            if (matchesAssignment(entry, assignment)) {
                entry.collectionLandZoneHeight = assignment.height;
                break;
            }
        }
    }
    return BlockInfoCatalogLandZoneHeightResult::Success;
}

std::size_t BlockInfoCatalog::Size() const {
    return entries_.size();
}

const std::vector<BlockInfoCatalogEntry> &BlockInfoCatalog::Entries() const {
    return entries_;
}

std::size_t BlockInfoCatalog::CollectionLandZoneHeightCount(
        std::string_view collection) const {
    std::size_t count = 0u;
    for (const BlockInfoCatalogEntry &entry : entries_) {
        if (entry.collection == collection &&
            entry.collectionLandZoneHeight.has_value()) {
            ++count;
        }
    }
    return count;
}

void BlockInfoCatalog::SetFindsBlocksOfAllEnvironments(bool value) {
    findsBlocksOfAllEnvironments_ = value;
}

const BlockInfoCatalogEntry *BlockInfoCatalog::FindForBlock(
        const CGameCtnReplayMapInputBlock &block,
        bool *ambiguous) const {
    if (block.CustomAuthor().has_value()) {
        if (ambiguous != nullptr) *ambiguous = false;
        for (const BlockInfoCatalogEntry &entry : entries_) {
            if (!entry.author.empty() &&
                entry.author == *block.CustomAuthor() &&
                block.Identifier().NameEquals(entry.identifier)) {
                return &entry;
            }
        }
        return nullptr;
    }
    const BlockInfoCatalogEntry *own = FindInOwnCollection(block, ambiguous);
    if (own != nullptr || !findsBlocksOfAllEnvironments_ ||
        !block.Identifier().HasName()) {
        return own;
    }
    for (const BlockInfoCatalogEntry &entry : entries_) {
        if (block.Identifier().NameEquals(entry.identifier)) return &entry;
    }
    return nullptr;
}

TerrainBlockName ReadTerrainBlockName(const std::string &blockName) {
    constexpr std::uint32_t variants = 14u;
    TerrainBlockName result;
    const std::size_t line = blockName.rfind('_');
    if (line == std::string::npos || line == 0u) return result;
    const std::string ending = blockName.substr(line + 1u);
    if (ending != "Custom") {
        for (std::uint32_t variant = 0u; variant < variants; ++variant) {
            if (ending == std::to_string(variant)) result.variant = variant;
        }
        if (!result.variant) return result;
    }
    result.terrain = blockName.substr(0u, line);
    return result;
}

const BlockInfoCatalogEntry *BlockInfoCatalog::FindTerrainOfCustomBlock(
        const CGameCtnReplayMapInputBlock &block) const {
    const TerrainBlockName name =
            ReadTerrainBlockName(block.Identifier().Name());
    if (name.terrain.empty()) return nullptr;
    for (const BlockInfoCatalogEntry &entry : entries_) {
        if (entry.identifier == name.terrain &&
            (name.variant ? entry.blockType == EBlockType::Frontier
                          : entry.blockType <= EBlockType::Frontier)) {
            return &entry;
        }
    }
    return nullptr;
}

const BlockInfoCatalogEntry *BlockInfoCatalog::FindInOwnCollection(
        const CGameCtnReplayMapInputBlock &block,
        bool *ambiguous) const {
    if (ambiguous != nullptr) {
        *ambiguous = false;
    }
    if (!block.Identifier().HasName()) {
        return nullptr;
    }

    const std::string &collection = block.Collection().Name();
    const BlockInfoCatalogEntry *match = nullptr;
    std::size_t matchCount = 0u;
    for (const BlockInfoCatalogEntry &entry : entries_) {
        if (!block.Identifier().NameEquals(entry.identifier) ||
            (!collection.empty() && collection != entry.collection)) {
            continue;
        }
        match = &entry;
        ++matchCount;
        if (matchCount > 1u && collection.empty()) {
            if (ambiguous != nullptr) {
                *ambiguous = true;
            }
            return nullptr;
        }
    }
    return matchCount == 1u ? match : nullptr;
}

const BlockInfoCatalogEntry *
BlockInfoCatalog::FindForIdentifierAndCollection(
        std::string_view identifier,
        std::string_view collection) const {
    const BlockInfoCatalogEntry *match = nullptr;
    std::size_t matchCount = 0u;
    for (const BlockInfoCatalogEntry &entry : entries_) {
        if (entry.identifier != identifier || entry.collection != collection) {
            continue;
        }
        match = &entry;
        ++matchCount;
    }
    return matchCount == 1u ? match : nullptr;
}

std::optional<std::string> BlockInfoCatalog::CollectionNameForMapInput(
        const CGameCtnReplayMapInput &mapInput) const {
    for (const CGameCtnReplayMapInputBlock &block : mapInput.Blocks()) {
        const BlockInfoCatalogEntry *entry =
                FindInOwnCollection(block, nullptr);
        if (entry != nullptr && !entry->collection.empty()) {
            return entry->collection;
        }
    }
    return std::nullopt;
}
